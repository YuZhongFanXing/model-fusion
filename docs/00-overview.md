# 多模型融合推理：项目全貌与演进

本仓库包含 JMuse 多模型融合推理的源码和说明文档。当前代码来自 [jmuse-fusion 的 DSX 分支](https://gitlab.jmuse.cn/developers/jmuse-fusion/-/tree/feat/dsx-agent-interrupt-256k?ref_type=heads) 的提交 `e4ec148c22267d5acad71ddef2b400f16a7d89e7`。模型权重和本机运行制品不包含在 Git 中，完整部署还需按根目录 README 准备外部资产。

## 一分钟理解

系统让 **Main 模型负责最终生成**，让 **Base 与领域模型 Domain 的分布差异**修正 Main 当前步的部分候选分数。客户端只与 Gateway 通信。同一步中，Main 的前向/预取与 Base、Domain 的辅助评分可以重叠；等 Main 分数和稀疏差分都就绪后才融合选词，再把实际选中的 token 提交回三侧状态。Domain 不独立写一段答案，也不是三个模型投票。

```mermaid
flowchart TB
    C[客户端 / Agent] --> G[Gateway API]
    G --> P[第 n 步：同一已提交前缀]
    P --> M[DSX Main 前向 / 预取]
    P --> R[构造辅助候选树]
    R --> B[Base 评分]
    R --> D[Domain 评分]
    B --> T[跨 Tokenizer 转换与稀疏差分]
    D --> T
    M --> F[融合点：等待 Main 分数和差分]
    T --> F
    F --> S[选出最终 token]
    S --> K[提交到 Main / Base / Domain]
    K --> O[Gateway 返回 token；下一步使用新前缀]
```

对可融合候选 `t`，核心关系可以简化为：

```text
最终分数(t) = Main 分数(t) + 融合权重 × [Domain 对 t 的分数 - Base 对 t 的分数]
```

实际实现还涉及概率质量校正、跨 Tokenizer 转换、候选支持集、采样约束和状态提交。**没有被稀疏差分覆盖的 Main token 保持原分数**，不是把 Main 的其余 logits 设为零。差分可以为空；执行了融合步骤也不等于每步都改变了选词。

## 阅读路线

| 想了解的问题 | 文档 |
| --- | --- |
| 从同 Tokenizer 原型到 DSX API，经历了哪些阶段和弯路？ | [演进时间轴](01-history.md) |
| 每个 token 如何评分、转换、融合和提交？为什么异步会出错？ | [机制与架构](02-how-it-works.md) |
| 从 vLLM 源码出发，怎样完成同 Tokenizer 协同推理、并行调度和对外 API？ | [vLLM 源码教程](04-vllm-collaboration-tutorial.md) |
| DSX + llama.cpp 接入后，如何定位瓶颈并优化逐 token 关键路径？ | [异构引擎加速教程](05-dsx-llama-speed-tutorial.md) |
| 九月以来，提速、跨 Tokenizer、评测和异构引擎服务如何衔接？ | [工作回顾](06-work-review.md) |
| 现在哪套配置能用？API 如何接入？速度和显存数字如何解读？ | [当前基线与边界](03-current-system.md) |

## 先区分三个时代

| 阶段 | Main / 辅助模型 | 核心变化 | 不宜混用的结论 |
| --- | --- | --- | --- |
| Phase 1 与早期提速 | Qwen3 30B / 两个 Qwen3 8B，同一 token 空间 | sparse diff、TFS/质量校正、定制 vLLM、RCG、异步与 GPU PSF | `26.9343 tok/s` 是这一阶段特定 64-token 测试条件下的完整链路结果 |
| Phase 3 跨 Tokenizer 与量化 | Main 与辅助模型 token 空间不同；后续有量化 Qwen3.5/Qwen3 组合 | 字节级转换、候选树、状态提交、引擎适配和权重量化 | `15.83 GiB` 是一次量化组合的**模型加载显存合计**，不是当前 DSX 服务峰值 |
| 当前 DSX Agent API 基线 | DSX DeepSeek Main / llama.cpp Qwen3.5 Base、Domain | DSX 与 llama.cpp worker、跨 Tokenizer 融合、长上下文、工具调用与取消 | 当前中文短窗归档测试 `7.14 tokens/s`，与早期性能测试不是同配置对比 |

这些阶段是技术演进顺序，不是一条配置逐项打开开关所得的可比实验。模型、硬件、引擎、上下文和计时口径均发生过变化。

## 当前系统能做什么

当前分支的 Gateway 对外提供 OpenAI-compatible 的 Chat Completions、Responses、Messages 接口，支持 JSON/SSE；已验证 Codex、Claude Code、OpenCode 执行读文件、改代码、运行测试的工具闭环。当前验收范围是文本、贪心生成以及**由客户端执行的 function tools**，不是服务端自行执行 Bash。断连和主动取消有清理确认机制。

公开入口默认监听 `127.0.0.1:18130`，模型别名 `dsx-fusion`。这代表本机可访问；让其他主机访问还需要部署者配置监听地址或反向代理、网络规则及鉴权。仅有 API 路由并不意味着已暴露到互联网。

当前基线使用两张 A100 80GB，实测总上下文容量 256000 Main tokens。权重、运行时、worker 二进制和模型文件不随本仓库提供；克隆代码后仍需准备这些资产。具体前置条件和当前限制见[当前基线与边界](03-current-system.md)。

## 证据与更新原则

本文档依据本地 `jmuse-fusion`、`phase3-quantized-release`、`jmuse-fusion-quantization` 和当前 DSX 分支中的 README、技术报告、提速复盘、量化评测及 API 文档整理。以源项目的具体配置、日志和测试报告为最终证据；本文档不把未经证实的阶段日期、早期实验结果或模型质量提升写成当前生产承诺。
