# 多模型融合推理

> 本仓库同时包含源码与项目演进说明。代码快照来自 GitLab `jmuse-fusion` 的
> `feat/dsx-agent-interrupt-256k` 分支提交 `e4ec148c22267d5acad71ddef2b400f16a7d89e7`。
> 新读者可先看[全貌总览](docs/00-overview.md)、[演进时间轴](docs/01-history.md)、
> [逐 token 融合机制](docs/02-how-it-works.md)、[vLLM 源码改造教程](docs/04-vllm-collaboration-tutorial.md)、[DSX + llama.cpp 加速教程](docs/05-dsx-llama-speed-tutorial.md)
> 和[当前 API/部署边界](docs/03-current-system.md)。

当前基线使用 **DeepSeek DSX Main + llama.cpp Qwen3.5 Base/Domain**，通过 vLLM 调度和
Gateway 提供 OpenAI-compatible JSON/SSE 接口。Main 决定最终输出，领域模型通过跨 tokenizer
概率转换和稀疏差分参与逐 token 推理。

| 角色 | 模型 | 执行后端 |
|---|---|---|
| Main | DeepSeek-V4.1-Flash-1017-dsx-t16 GGUF | DSX |
| Base | Qwen3.5-9B-Base-grease-v2 Q4_K_M GGUF | llama.cpp |
| Domain | Qwen3.5-9B-Domain-grease-v2 Q4_K_M GGUF | llama.cpp |

## 当前基线

2×A100 80GB。当前已实测 256000 总上下文容量，以及 Codex、Claude Code、OpenCode 的
读取文件、修改代码、运行测试工具闭环。Gateway 提供 Chat Completions、Responses、Messages，
支持 JSON/SSE、断连取消和主动取消；物理清理单独确认。

启用运行归档后的固定中文短窗实测吞吐为 7.14 tokens/s，此前记录为 13.73 tokens/s。长窗容量、客户端耗时和取消延迟见[验证基线](docs/implementation-summary.md)。
当前只验收文本、贪心生成和客户端执行的 function tools；不包含服务端 Agent 编排。

## 启动

在项目根目录使用 bash。以下命令对应原部署机器，其他机器需要先按[运行环境](docs/vllm-environment.md)准备模型、二进制和隔离运行时：

```bash
source configs/baseline.env.sh
bash scripts/start.sh --dry-run
bash scripts/start.sh --check
bash scripts/start.sh > var/run/baseline-start.log 2>&1 &
stack_launcher=$!
wait "$stack_launcher"
"$PYTHON_BIN" -m mm_infer.maintenance.dsx_affinity \
  --parent "$(cat var/run/baseline/main.pid)" \
  --binary var/build/dsx-agent/target/release/main-forward-worker --output var/run/baseline-affinity.json
bash scripts/status.sh
```

首次推理前必须应用上述 CPU 绑核修正；它仅作用于当前 manifest 的 Main 进程所拥有的 DSX 专家线程。
运行环境和跨机器部署要求见[环境说明](docs/vllm-environment.md)。

服务地址：`http://127.0.0.1:18130`，模型名：`dsx-fusion`。

```bash
curl -sS http://127.0.0.1:18130/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsx-fusion","messages":[{"role":"user","content":"说明润滑脂的作用。"}],"temperature":0,"max_tokens":64}'
bash scripts/stop.sh
```

## 文档与开发入口

源码入口：[`src/mm_infer/`](src/mm_infer/) 是服务与融合实现，
[`configs/`](configs/) 保存部署配置与运行时锁，
[`patches/`](patches/) 保存定制引擎补丁，
[`scripts/`](scripts/) 是启停和构建入口，
[`tests/`](tests/) 包含回归与真实服务验证。
历史与原理可从[全貌总览](docs/00-overview.md)进入。

- [架构与代码导航](docs/project-technical-document.md)
- [vLLM 源码到多模型协同推理服务教程：原生行为、补丁、并行与 API](docs/04-vllm-collaboration-tutorial.md)
- [DSX + llama.cpp 协同推理加速教程：并行、预取、驻留分数与测速](docs/05-dsx-llama-speed-tutorial.md)
- [九月以来的工作回顾：提速、跨 Tokenizer、评测与异构引擎服务](docs/06-work-review.md)
- [基线指标和验收边界](docs/implementation-summary.md)
- [OpenCode 接入、测试问题与请求日志](docs/opencode-usage.md)
- [API 参考](docs/openai-api-reference.md)
- [运行环境](docs/vllm-environment.md)与[配置说明](configs/README.md)
- [Tokenizer 运行资产](tokenizer_assets/README.md)
- [验证命令](tests/validation/README.md)、[脚本说明](scripts/README.md)、[开发约束](AGENTS.md)
- [开发范围与验收安排](docs/agent-api-context-development-plan.md)

当前配置是 `configs/local.yaml` + `configs/baseline.env.sh`。`tests/fixtures/` 中的配置只用于
回归测试。模型、动态库、运行环境和基线原始证据保留在本机，未纳入 Git。
