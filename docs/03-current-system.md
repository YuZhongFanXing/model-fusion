# 当前 DSX 基线、API 与证据边界

[返回总览](../README.md) · [演进时间轴](01-history.md) · [机制说明](02-how-it-works.md)

本页描述 [feat/dsx-agent-interrupt-256k 分支](https://gitlab.jmuse.cn/developers/jmuse-fusion/-/tree/feat/dsx-agent-interrupt-256k?ref_type=heads) 的已记录基线。它与早期 Qwen 同 Tokenizer 的提速实验、Phase 3 量化实验是不同配置。

## 组成与运行位置

| 角色 | 当前模型 / 后端 | 职责 |
| --- | --- | --- |
| Main | DeepSeek-V4.1-Flash-1017-dsx-t16 GGUF / DSX | 计算 Main 分数、决定最终输出；部分专家位于 CPU pinned arena |
| Base | Qwen3.5-9B-Base-grease-v2 Q4_K_M GGUF / llama.cpp | 给领域差分提供参考分布 |
| Domain | Qwen3.5-9B-Domain-grease-v2 Q4_K_M GGUF / llama.cpp | 提供领域调整后的分布 |
| Gateway | `127.0.0.1:18130` | 客户端唯一推荐入口；路由、协议适配和流式返回 |
| vLLM / native bridge | Main 内部服务 | 调度请求并调用 DSX、llama.cpp worker |
| ControlPlane | 内部服务 | 注册和健康信息 |

当前机器基线是两张 A100 80GB。GPU0 驻留 DSX Main；GPU1 承担部分 DSX 专家及两个辅助模型；部分专家在 CPU。当前 native 路径不是早期“独立 Domain gRPC 服务”的进程布局。本仓库包含应用源码、配置、补丁和测试，但模型权重、GGUF、部分 tokenizer、DSX 与 llama.cpp 运行二进制、定制 vLLM 环境属于外部运行制品，**不能只靠 clone 源码自动获得可运行环境**。

## API 能力与限制

- 模型别名：`dsx-fusion`。Gateway 提供 Chat Completions、Responses、Messages 的 JSON/SSE，以及客户端可执行的 function tools。
- 已有 Codex、Claude Code、OpenCode 的真实闭环验证：读取文件、修改代码、运行测试、回传工具结果。工具由客户端执行；服务端本身不代替客户端运行 Bash。
- 当前验收是文本与贪心生成。多模态、服务端 Agent 编排、全部客户端插件和所有工具模式不属于已验收范围。
- 默认绑定 `127.0.0.1`，仅本机可直接访问。跨机器使用需要配置监听/反向代理、网络规则和鉴权，不能只把 URL 发给外网客户端。
- 可通过断连或带请求 ID 的主动取消打断。传输关闭与模型物理清理是两个状态；要以清理确认判断 worker 状态是否释放。

请求示意（服务已按本仓库配置并备齐外部制品时）：

```bash
curl -sS http://127.0.0.1:18130/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Id: example-1' \
  -d '{"model":"dsx-fusion","messages":[{"role":"user","content":"说明润滑脂的作用。"}],"temperature":0,"max_tokens":64}'
```

完整路由、认证、SSE 终止事件、取消状态及客户端配置以[API 参考](openai-api-reference.md)为准。

## 上下文与性能怎样解读

当前记录验证了 **256000 Main tokens 总上下文容量**，不是保证任意长文检索质量。Main 的规范上下文、辅助逻辑视图以及 Base/Domain 的物理窗口是不同预算；跨 Tokenizer 转换后的辅助 token 数仍要单独检查。当前每次输出上限和辅助窗口随本仓库配置变化，不能仅凭 Main 的总窗口推断所有请求都能成功。

运行归档开启后，固定中文短窗测试记录为 **7.14 tokens/s**；更早未按同样归档条件的记录为 **13.73 tokens/s**。二者不能简单当作模型退化百分比。早期 Qwen 同 Tokenizer 栈的 `26.9343 tok/s` 更是另一模型、引擎和测试合同下的数字。报告吞吐时应同时给出请求内容、输入/输出长度、并发、缓存、采样方式、Gateway 转发方式和归档开关。

同理，Phase 3 量化组合的 `38.53 → 15.83 GiB` 比较的是**加载模型权重时的显存记录**；服务运行时还会占用 KV cache、图、缓冲与其他工作区。它既不是当前 DSX 的显存要求，也不是完整服务峰值。

## 复现与排查入口

根目录 [README](../README.md) 给出 `configs/baseline.env.sh`、启动预检、服务状态、CPU 专家线程绑核和请求示例。当前构建依赖固定 vLLM wheel、GGUF 与原生 worker；跨机器部署必须重新准备动态库、解释器、二进制与设备映射。详细资料在本仓库的：

1. [架构与代码导航](project-technical-document.md)：当前进程、逐步融合、PromptView、生命周期。
2. [实现与验收摘要](implementation-summary.md)：容量、测试口径与验收限制。
3. [API 参考](openai-api-reference.md)：协议、请求字段、取消与客户端接入。
4. [运行环境](vllm-environment.md)：制品、GPU/CPU 前置条件和环境锁。

当报告“API 可用”时，应区分四层：路由存在、服务正在监听、目标网络可连通、请求能通过鉴权并完成实际推理。文档记录的是能力和测试结果，不代表当前某台机器此刻正在运行服务。
