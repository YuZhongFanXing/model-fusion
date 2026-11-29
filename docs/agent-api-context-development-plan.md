# 开发范围与验收安排

开发分为两个阶段：Phase1 接入项目内部的 tokenizer/引擎配置；Phase2 提供 Agent 可用的公共 API。
内部适配能力不对 Agent 暴露，也不把整套服务设计为业务流水线。当前能力与测量值以
[架构](project-technical-document.md)、[API 参考](openai-api-reference.md)和
[验证基线](implementation-summary.md)为准。

## Phase1：项目内部配置与适配

此阶段已接入当前 DSX Main + llama.cpp Base/Domain 组合：

- 严格 v4 配置选择实际引擎、模型、tokenizer、GPU、物理窗口和辅助逻辑窗口。
- 角色工厂与能力声明位于 `execution/`；结构识别、语义指纹和 GGUF ID 检查位于 `tokenization/`。
- 当前支持 byte-level BPE、显式特殊符号映射、辅助填充 ID 和跨 tokenizer 概率转换。
- 评分、canonical commit、SubQuery 切换和部分提交失败后的隔离都有回归覆盖。
- 当前组合已通过真实 GPU 融合基线；新引擎或 tokenizer 必须提供实现、制品和契约证据。

后续适配保持这两个内部扩展入口。新模型不能只改配置名称就被登记为支持。
具体配置和注册方法见 [配置说明](../configs/README.md)。

## Phase2：公共 API、配置与测试

核心实现已接入，并完成下表中的真实验证；**Phase2 全部验收尚未结束**。

| 工作项 | 当前交付 | 验收状态/剩余工作 |
|---|---|---|
| 单一融合入口 | `dsx-fusion`；Chat/Completions、Responses、Messages、count_tokens | 已通过 JSON/SSE 与三个实际客户端的小型任务 |
| 工具调用 | V4.1 模板和 parser、工具历史、namespace、客户端回传结果 | 已通过读取、修改、运行测试闭环；默认插件与完整工具类型待扩展 |
| 约束生成 | required/named 工具及 JSON schema 掩码作用于最终融合评分 | 已有 GPU canary；auto strict、custom/freeform tools 明确拒绝 |
| 请求控制 | 异步代理、总 deadline、断连/主动取消、身份隔离、有界记录 | 100 次混合取消、后续请求和排队隔离通过；实际交互界面停止/续接仍需验证 |
| 物理取消 | 独立控制标记、DSX 协作检查、prefetch join、原生 cleanup ack | 解码通常 0.1–0.4 秒；8K prefill 约 8 秒，延迟目标未达标 |
| Main 长窗 | 公共总预算 256000、物理 262144、chunk 4096 | 8K/32K/64K/128K/256000 容量梯度通过；长文质量仍需专门验收 |
| 辅助小窗 | 3072 Main-token 视图、16384 auxiliary-token 物理容量、2048-token SubQuery | 实测范围见验证基线。极端膨胀时的自适应收缩和工具结构裁剪仍有工作 |
| 配置与复现 | 维护 manifest、客户端验证配置、DSX patch/build identity | 已交付；每次升级模型、客户端、引擎都复测对应范围 |

### 1. 接口边界

Agent 连接普通模型接口；服务执行模板渲染、token 化、预算、确定性裁剪、调度、融合、流式输出和请求清理。
工具执行、任务编排、会话保存、摘要、语义裁剪、检索和长期记忆由 Agent/Context 层负责。

Responses 当前采用客户端回传完整历史、`store=false` 的方式，不实现服务器端会话记忆。
不支持的有行为含义的能力应明确拒绝，不能接受后静默丢弃。
所有协议输出保持真实状态、调用 ID、参数类型和 usage；断流不能补造成工具成功或正常结束。

### 2. 后续开发优先级

1. **取消尾延迟与排队隔离**：区分受理、最后一次模型工作、全部物理清理；定位 prefill 约 8 秒的等待，
   缩短不可中断区间并补足迟到结果、请求间隔离、grammar/tool 参数生成中止场景。
   原目标为取消受理 p95 ≤200 ms、计算停止与清理 p95 ≤2 s、最大 ≤5 s；当前 prefill 尚未满足。
2. **真实客户端停止与续接**：分别在首 token 前、正文生成中、工具参数中停止，确认对应请求终止，
   然后继续同一客户端任务。客户端已经执行的工具由客户端停止，服务不能替客户端回滚。
3. **辅助窗口的确定性收缩**：按实际 Base/Domain token 数，保留树路径和生成余量；超限时按显式策略
   迭代收缩视图并记录区间、投影计数与配置指纹。不得用 Main token 数假定辅助 token 数。
   当前实现是实际容量检查与超限拒绝，没有自动收缩。UTF-8 裁剪字节必须保真。
4. **工具结构与长结果**：制定并验证辅助视图中的 schema、调用 ID 和结果关联边界；结构无法装入时
   明确拒绝。当前 head/tail token 策略不提供完整工具结构保留承诺。Main 的完整规范输入始终保留。
5. **长文与持续任务**：在 32K、128K、256000 下加入中文、代码、大工具结果、跨窗口生成和固定答案任务；
   分别衡量容量、质量、TTFT、生成吞吐、CPU/GPU 内存及连续任务资源趋势。
6. **短窗吞吐回归**使用固定中文 prompt 和 10×64 tokens，当前实测 13.729 tokens/s。
   变更融合选词或 worker 传输时，同时检查吞吐、工具语法约束和最终 token 提交。
7. **扩大协议能力**：根据实际新客户端需求接入 custom/freeform、auto strict 或其他能力，提供完整解析、
   约束和真实任务证据后启用。未知模型、引擎与 tokenizer 不能沿用当前结果。

### 3. 与项目对应的测试流程

测试不是产品业务流程。每层用其能证明的证据，CPU mock 不代替 GPU，HTTP 200 不代替工具任务成功。

| 层级 | 检查内容 | 入口 |
|---|---|---|
| CPU unittest | 配置不可变、词表、投影、融合/grammar、生命周期、协议/错误、工具参数与历史 | `tests/unit/`、`integration/`、`contract/` |
| 制品检查 | protobuf、固定 vLLM 补丁与 runtime lock、DSX 原始文件/patch/build identity | `maintenance.proto_codegen`、`vllm_patch_manifest`、`dsx_build --check` |
| 原生融合 | 非空差分、集外赢家、规范提交、rollover、请求表清空、重复输出 | `validate_native_baseline.py` |
| 公共协议 | 中文/emoji、rollover、JSON schema、输入/输出超限 | `validate_agent_contract.py` |
| 上下文容量 | 精确输入+输出预算、SSE 终态、TTFT、内存采样 | `validate_context_windows.py` |
| 取消压力 | 三协议、JSON/SSE、断连/主动取消、预填充/解码、清理确认和后续请求 | `validate_cancellation.py` |
| 真实客户端 | 独立工作目录读/改/测、实际工具结果、独立文件与测试复核 | `validate_agent_clients.py` |
| 性能 | 固定输入、预热、串行固定 token 输出，单独测量、不并行运行其他测试 | `scripts/benchmark_gateway_contract.py` |

GPU 测试只操作当前 manifest 拥有的进程，不清空其他任务。新结果使用新目录，记录源码/配置/制品身份。
保留当前结果所需的架构、说明和证据；不新增开发日记或重复总结。

### 4. 完成条件

Phase2 完整验收需要当前接口、三个客户端工具任务、停止/续接、请求隔离、256000 容量、辅助小窗策略、
约束生成和资源回收都有可重复证据，并明确性能与能力边界。
已经通过的条目保持可复现；尚未实现或未达标的条目继续登记，不以配置值或端点存在替代验收。
