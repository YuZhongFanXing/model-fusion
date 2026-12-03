# 多模型融合推理面试问答

系统让主模型 Main 生成每一个 token。参考模型 Base 和领域模型 Domain 对当前前缀评分，项目把两者的分数差转换成对 Main 候选的修正。Main 结合自身分数和生成约束选词，再把最终 token 提交给辅助状态。早期方案用同 Tokenizer 的 vLLM 模型验证融合与提速。当前由 vLLM 调度，DSX 执行 Main，llama.cpp 执行 Base 和 Domain，Gateway 提供服务入口。[融合原理](02-how-it-works.md) · [当前系统](03-current-system.md)

```mermaid
flowchart LR
    Prefix["当前已提交前缀"] --> Main["Main 计算候选分数"]
    Prefix --> Base["Base 评分"]
    Prefix --> Domain["Domain 评分"]
    Base --> Delta["对齐候选并计算差分"]
    Domain --> Delta
    Main --> Select["融合分数与生成约束，选出 token"]
    Delta --> Select
    Select --> Commit["提交 token，推进三侧状态"]
```

- [推理加速（001–025）](#推理加速)
- [API 封装（026–050）](#api-封装)
- [评测体系（051–075）](#评测体系)
- [vLLM 二次开发（076–100）](#vllm-二次开发)

早期性能细项来自本地《初代推理问题与提速方案总结》和《单次前向 + GPU 差分 + 稀疏传输方案》。第 060–063、065 题的质量数据来自本地《Phase 1 融合完成报告》revision2。当前服务的数字来自仓库的验证基线。文中也给出面试时可讨论的实验设计，例如第 066 题的领域评测对照与第 098 题的升级验证。[性能演进](01-history.md) · [当前实测](implementation-summary.md)

## 推理加速

### 001. 早期三模型融合慢在哪里，你会先量什么？

原型的每个生成步需要两路辅助模型选候选、补评分，之后主模型前向、融合和采样。先按同一个请求和生成步记录三路前向、模型间通信、融合与提交的起止时间，再从客户端记录首 token 和总耗时。根据时间线判断哪个阶段决定下一步何时开始。[性能演进](01-history.md)

### 002. Prefill 和 Decode 分别在做什么，为什么要分开测？

Prefill 处理输入前缀并建立模型状态，最后一个输入位置的分数用于生成首 token。Decode 在已提交前缀上重复执行下一步预测。长输入会增加首 token 前的计算，逐 token 的辅助调用则可能持续拖慢 Decode。项目分别记录首 token 延迟、后续输出速度和端到端吞吐。[异构引擎测速](05-dsx-llama-speed-tutorial.md)

### 003. Main 与辅助模型并行后，一步生成的关键路径怎么变化？

串行时要先等辅助评分，再做 Main 前向。异步派发让两边基于同一步的已提交前缀同时工作，理想情况下等待约为两路耗时的最大值，之后仍需做分数读取、融合、选词和提交。下一步必须使用本步真正选出的 token，收益来自步内重叠。[逐步融合流程](02-how-it-works.md)

### 004. 辅助模型原来为什么要做四次前向，RCG 怎样降到两次？

Base 和 Domain 首先各跑一次选候选。当最终候选集确定后，两侧要分别给整组候选补上真实分数，原高层接口只返回部分分数，因此各跑第二次。RCG（Resident Candidate Gather）保留两侧首次前向的 logits，候选确定后按索引读取，辅助前向由每步四次变为两次。[早期提速记录](01-history.md#为什么推理加速很难)

### 005. 一个 token 没进入某一侧 top-k，为什么 RCG 仍能给它算分？

top-k 只是对外输出的候选视图。首次前向已经产生完整 logits，RCG 可以在驻留行上按 token ID 取该 token 的 logit，再减去全词表 logsumexp 得到 logprob。这样可以用两路真实分数计算差分，避免把未返回分数补成零或人为下界。[稀疏分数与缺失候选](02-how-it-works.md#稀疏融合到底稀疏在哪里)

### 006. 为什么驻留 logits 还要用 generation 标记？

如果 worker 只保存最新一行 logits，别的请求或下一步前向可能在当前 gather 之前覆盖它。每次捕获生成独立 generation，后续读取携带同一个值并一次性消费。缺失、错版本和重复消费都会报错。有界保留还能防止异常路径不断积累 GPU 张量。[异步状态修复](02-how-it-works.md)

### 007. 早期全词表融合为什么慢？怎样判断是不是跨设备通信的问题？

历史辅助侧探针中，CPU 全词表路径约 5.51 token/s，串行稀疏路径约 10.33 token/s。全词表路径把两侧分数经高层接口转成 CPU 端结果，整理 token 索引约花 29.89 ms，随后 CPU 差分、融合和 argmax 约花 0.34 ms。计时范围截至辅助侧本地选词。要比较 GPU 稠密与稀疏方案，可固定前向、设备放置和同步，只改变差分与选词方式。[早期性能演进](01-history.md#为什么推理加速很难)

### 008. GPU 稀疏融合具体优化了 Main 的哪一步？

CPU 路径会把 Main 的整行 logits 移到 CPU，做物化和合并，再交回采样路径。GPU 路径按少量 token ID 对 Main 的 logits 执行 scatter-add。相同基准下，并行两阶段评分加 CPU 融合约 6.32 token/s，切到 GPU 稀疏融合后约 11.52 token/s。两者的差值包含搬运、同步和合并方式的共同变化。[早期性能演进](01-history.md#为什么推理加速很难)

### 009. 早期为什么要用 MIG，开了以后就一定更快吗？

早期用两个 MIG 实例分别运行 Base 和 Domain，隔离显存与部分计算资源，减少两路辅助模型共驻整卡时的争用。单实例也只能使用划分后的硬件资源，收益取决于切片大小、模型占用和负载。验证时要比较同负载阶段耗时，并区分早期 MIG 布局与当前 DSX 共卡部署。[设备放置与缓存](05-dsx-llama-speed-tutorial.md)

### 010. 双 MIG 探针约 34 token/s，为什么完整融合只有约 26.93 token/s？

双 MIG 探针测的是两路辅助模型一次前向和同步的阶段速度。完整请求还要等待 Main、读取驻留候选、经由进程通信、融合、采样、提交并进入下一次调度。前向可以重叠，依赖当前 token 的结果合并和状态提交仍留在关键路径。[探针与端到端指标](01-history.md#为什么推理加速很难)

### 011. 开启 prefix cache 后，为什么仍要检查逻辑前缀长度？

缓存命中后本轮实际计算的 token 数可能少于逻辑前缀长度。分块 prefill 还会把一个请求拆到多个调度步。项目按请求检查三路缓存和分块进度，非生成块等待辅助状态追平，真正能产出新 token 时才使用对应差分。[缓存与分块状态](02-how-it-works.md)

### 012. 常驻线程池优化了什么，怎么判断它是否值得保留？

早期每个生成步创建线程派发辅助任务，会反复承担创建、调度和退出成本。常驻线程池复用执行线程，每步只提交任务。验证时用同一模型、缓存、输入和输出长度对照，并观察提交到任务开始的耗时、结果回收和取消后的线程数。[并行执行与调度](04-vllm-collaboration-tutorial.md)

### 013. TTFT、Decode 速度和端到端吞吐怎么计算？

TTFT 从客户端发起请求计到收到首个生成 token。单请求 Decode 速度可用首 token 以后的生成量除以首 token 到结束的时间，例如生成 64 个时取 63 个。单请求端到端速度用全部输出 token 数除以总耗时。多请求吞吐用所有请求的输出量除以整段测试的墙钟时间。流式事件可能包含多个 token，应使用 token 计数或 usage。[vLLM 基准指标](https://docs.vllm.ai/en/stable/benchmarking/cli/) · [项目测试口径](05-dsx-llama-speed-tutorial.md)

### 014. 早期 TTFT 异常高，为什么改 Gateway 就能解决一部分？

早期网关用 `read(8192)` 读取上游 SSE，调用可能等凑够数据或流结束才返回，首段在模型生成后仍被网关缓存。改成 `read1(8192)` 后已有数据可尽早转发，恢复客户端计时。前向重叠等改动则缩短了模型侧等待。[流式链路演进](01-history.md)

### 015. 面试中怎么严谨地讲 5.22 到 26.93 token/s？

这是早期同 Tokenizer 三模型的端到端单请求基准，固定 prompt 和 seed，输出 64 token，预热后正式测 10 轮。缓存全关时，串行 CPU 融合测得 5.22 token/s，异步 RCG 加 GPU 稀疏融合测得 22.91 token/s。全开缓存并加入持久派发与状态修复后，端到端为 26.93 token/s，Decode 为 27.63 token/s，平均 TTFT 为 95.5 ms。[基准说明](01-history.md#为什么推理加速很难)

### 016. 如果融合算子已很快，下一步该从哪里找性能瓶颈？

早期 189 个纯 Decode 步的诊断中，Base/Domain 并行前向平均约 30 ms，Main 在融合点平均等待约 26 ms，GPU 稀疏更新平均约 0.24 ms。优先查辅助前向长尾、通信和提交后的串行间隔，再用轻量追踪与关闭详细日志的性能基准复测。[关键路径与实验口径](01-history.md#为什么推理加速很难)

### 017. 如果面试官只问并行化本身的效果，哪组数据更合适？

早期固定基准同时关闭三模型的 prefix cache，同步 RCG 加 GPU 稀疏融合测得 16.53 token/s，改为异步派发后测得 22.91 token/s，约提升 38.5%。对照保留驻留分数读取和 GPU 上的融合方式，可以把收益解释为 Main 与辅助计算的重叠及这条异步调度路径的整体影响。[性能演进](01-history.md#为什么推理加速很难)

### 018. DSX 的前缀预取怎样减少等待，又怎样保证前缀正确？

请求准入并拿到 prompt token IDs 后可提交 `prepare_prefix`，与辅助评分重叠。读取候选前等待在途任务，并校验请求 ID 和完整前缀。匹配时从已准备状态读取分数，失配时重建状态并重放正确前缀。预取只准备物理状态，最终 token 由后续提交确定。[DSX 预取实现](../src/mm_infer/llama_cpp/native_backend.py)

### 019. DSX 稀疏评分减少的是哪类传输，能节省多少字节？

常见路径在 DSX 设备侧按候选 ID 取分，只返回候选 logits 和 Main 原始最高分等信息。触发完整词表回退时，单行包含 129280 个 float32 分数，数据帧为 517120 字节。实际节省还取决于稀疏候选数、回退频率和元数据，字节量需要与 IPC 耗时一起评估。[候选读取与回退](05-dsx-llama-speed-tutorial.md)

### 020. 为什么 Main 原第一名被负差分压低时可能需要全词表回退？

设原分数 A=10、B=9、C=8，差分只覆盖 A 且为 −3。仅看已知候选会把 A 当作最高分 7，实际集外 B=9 获胜。如果已知修正后最高分无法越过原分数上界，就读取同一前向留下的完整分数后重新比较。语法掩码排除已知赢家也可能触发回退。[稀疏选词代码](../src/mm_infer/llama_cpp/dsx_worker.py) · [约束与回退](../src/mm_infer/llama_cpp/native_backend.py)

### 021. 两路 llama.cpp worker 已并行派发，怎样确认 GPU 真正重叠？

双线程池可以分别向独立 worker 同时提交任务，两路在当前部署中共用 GPU1。先对比同轮两侧的开始、结束与整体墙钟时间，再按需用 GPU 时间线核对 kernel 是否重叠，最后和串行诊断开关做对照。函数同时发出只能证明主机端并发。[评分调度实现](../src/mm_infer/llama_cpp/native_rounds.py)

### 022. llama.cpp 为什么要复用候选树分支状态，微批限制怎么验证？

候选分支共享前缀，复用对应序列状态可以减少重复计算。Qwen3.5 还包含混合状态，批处理方案必须保持分支复制正确。当前部署使用 hybrid sequence copy/chunk 路径和 `n_ubatch=1`。验证可把同一分支的复用结果与保守重算逐项比较，检查候选、logits 及最终 token。[llama.cpp 分支实现](../src/mm_infer/llama_cpp/native_worker.cpp)

### 023. 当前 DSX 部署用了两张卡，怎么拆解显存和算力开销？

当前两张 A100 上，GPU0 主要承载 DSX，GPU1 还放部分 DSX 专家和两路 Qwen，另有专家存于主机锁页内存。定位时分别记录各进程的权重、KV 或循环状态、计算缓冲以及各阶段 GPU 占用，结合峰值显存和等待区间判断是容量限制还是设备争用。[实际资源分配](implementation-summary.md#两张-a100-的实际分配)

### 024. 长工具请求首段正文为什么要等数十秒，有哪些证据？

8 条 Harness 工具请求都携带 36 个工具定义，首段正文延迟中位数是 30.29 秒，7 条的 DSX 首次前缀准备时间高于双辅助 worker 的首次评分时间。当前关闭 DSX 跨请求 KV 复用，追加工具和历史会增加 prefill。还要看请求入队到首次 worker 调用的间隔，才能分清排队与计算各占多少。[长工具请求实测](implementation-summary.md#首段输出耗时)

### 025. DSX 短窗的 3.744、13.729 和 7.143 token/s 能怎样比较？

报告记录同一固定短窗基准修复前约 3.744、维护配置约 13.729 token/s，后者预热 1×64、正式串行 10×64，平均首 token 0.699 秒。另一次启用阶段归档时测得 7.143 token/s。前两值覆盖多项变更，归档的单独影响仍需在同一时段做配对开关实验。[验证报告](implementation-summary.md#当前短窗吞吐)

## API 封装

### 026. vLLM 已经提供 HTTP 服务，为什么项目还加了一层 Gateway？

Gateway 对客户端公布统一的模型名，管理路由、参数校验、协议兼容和取消。vLLM 后端专注接收推理请求和安排执行，DSX 和 llama.cpp worker 负责实际前向。这样内部模型或部署方式变化时，客户端仍用同一入口和模型名。[Gateway 实现](../src/mm_infer/api/gateway.py)

### 027. 从一次 `POST /v1/chat/completions` 请求讲起，系统如何返回答案？

FastAPI 接收请求，校验请求体和生成参数，解析融合模型路由，生成内部请求 ID，把请求转发给 vLLM。vLLM 安排协同推理，项目执行层从三路结果得到最终 token。Gateway 按请求模式返回完整 JSON 或逐步转发 SSE。[Gateway 实现](../src/mm_infer/api/gateway.py) · [系统架构](project-technical-document.md)

### 028. 客户端填 `dsx-fusion`，Gateway 怎么找到实际后端？

配置把公共别名 `dsx-fusion` 映射到内部融合路由。Gateway 通过 ControlPlane 的注册快照查找可用记录，生成路由头，再把请求发到配置的 vLLM 地址。返回时，代理把协议响应中的模型字段恢复为公共别名。[路由实现](../src/mm_infer/api/gateway.py) · [代理实现](../src/mm_infer/api/proxy.py)

### 029. 当前 API 的辅助请求会经过独立的 Domain gRPC 服务吗？

当前 DSX 路径由 Main 进程中的 native backend 协调 DomainRuntime，再调用独立的 DSX、llama.cpp worker 进程。ControlPlane 仍负责注册和健康状态。早期同 Tokenizer 服务部署则曾用独立的 Domain gRPC 数据服务。[系统架构](project-technical-document.md)

### 030. 如何区分参数错误、模型不存在、并发上限和后端不可用？

请求体或参数违反接口约定时返回 400。公开模型名未知时返回 404。达到 Gateway 活跃请求上限时返回 429。已登记的模型不可路由或无法连接推理后端时返回 503。响应错误码和请求 ID 可以辅助定位具体失败阶段。[代理实现](../src/mm_infer/api/proxy.py) · [请求生命周期](../src/mm_infer/api/lifecycle.py)

### 031. 为什么 API 收到 `temperature=0.7` 或 Completions 的 `logprobs=0` 会报错？

当前执行路径只支持文本贪心生成，Gateway 将缺省温度设为 0 并拒绝显式非零温度。Completions 的 `logprobs=0` 仍请求返回被选 token 的对数概率，也会在准入时被拒绝。Chat 的 `logprobs=false` 表示关闭该字段。[准入校验](../src/mm_infer/api/validation.py) · [API 参考](openai-api-reference.md)

### 032. 报告里的 256000 和 4096 分别表示什么？

256000 是 Main 模板渲染后的输入与预留输出共享的总 token 预算，工具定义和历史也计入。4096 是当前配置下单请求的输出上限。Responses 使用 `max_output_tokens`，Messages 使用 `max_tokens`，Chat 的两个输出预算字段只能选一个。[API 参考](openai-api-reference.md)

### 033. 为什么 Responses 客户端每一轮都要把历史发回来？

当前 Gateway 将 `store` 设为 `false`，要求客户端把历史放入新请求的 `input`。工具调用结果也由客户端按调用 ID 回传。对 `previous_response_id` 等服务器会话引用的请求，Gateway 在准入阶段明确拒绝。[准入校验](../src/mm_infer/api/validation.py) · [API 参考](openai-api-reference.md)

### 034. 同一个服务怎样接通 Codex、Claude Code 和 OpenCode？

已验证的 Codex 配置走 `/v1/responses`，Claude Code 走 Anthropic 风格的 `/v1/messages`，OpenCode 走 OpenAI 兼容接口。三个入口都使用公开模型别名 `dsx-fusion`。端到端测试核对了文件读取、修改、测试执行和工具结果回传。[客户端验证](openai-api-reference.md#已实测客户端配置)

### 035. Responses 的工具 namespace 如何适配后端？

`ResponsesTools` 将 namespace 下的函数名编码为 `namespace::name`，同时转换历史工具调用和指定工具的 `tool_choice`。Gateway 保存名称映射，把 JSON 或 SSE 返回的工具调用恢复为原来的 namespace 和函数名，并拒绝重复的工具标识。[工具适配代码](../src/mm_infer/api/responses_tools.py)

### 036. 工具参数可能分多次生成，什么时候可以交给客户端执行？

自动工具模式由 DeepSeek-V4.1 的 DSML parser 识别工具名并完整解析该次调用参数，再返回工具参数增量。客户端根据收到的工具调用执行操作并回传结果。验证用例覆盖参数未完成时的输出，以及 JSON 与流式解析的一致性。[API 参考](openai-api-reference.md) · [协议测试](../tests/unit/api/test_agent_protocols.py)

### 037. 指定工具、自动选工具和 JSON Schema 约束有什么区别？

`required`、指定函数和结构化输出使用 vLLM 的语法约束，合法 token 掩码约束融合后的最终选词。`auto` 依靠 DSML parser 解析模型生成的工具调用，当前部署对 `auto` 搭配显式 `strict=true` 返回 400。[API 参考](openai-api-reference.md) · [准入校验](../src/mm_infer/api/validation.py)

### 038. Gateway 怎样实现 JSON 和 SSE 两种返回模式？

非流式路径收集上游响应字节，再恢复模型别名并返回 JSON。流式路径用 HTTPX 的异步字节迭代读取上游，将输出包装成 `StreamingResponse`。SSE 数据行可以在转发时调整模型字段、工具元数据和 Responses namespace。[代理实现](../src/mm_infer/api/proxy.py) · [Gateway 实现](../src/mm_infer/api/gateway.py)

### 039. 一次网络读取能对应一个 SSE 事件或一个 token 吗？

同一次读取可能只包含半行，也可能包含多个事件。代理保留未结束的字节，按换行提取完整行，再处理 `data:` 行并转发。内容增量、工具参数和终止消息都可能出现在流里。Chat 请求可用 `stream_options.include_usage=true` 获取服务端 token 计数。[SSE 代理](../src/mm_infer/api/proxy.py) · [API 参考](openai-api-reference.md)

### 040. 客户端怎么判断 SSE 正常完成还是中途断开？

Chat 和 Completions 的正常终止标记是 `[DONE]`，Responses 是 `response.completed`，Messages 是 `message_stop`。若连接结束且未收到相应标记，客户端应按未完成处理。Gateway 在取消截断时直接结束传输，保留真实的完成状态。[API 参考](openai-api-reference.md) · [请求生命周期](../src/mm_infer/api/lifecycle.py)

### 041. 怎样验证首 token 延迟究竟出在模型还是 API 转发？

关联同一个请求的首个模型输出、Gateway 首次收到有效增量和客户端首个增量，再检查后续增量的间隔。可以用合成 SSE 上游有间隔地发送多块，观察代理是否及时交付。早期 `read(8192)` 的积聚现象就是对照时要排除的一类影响。[日志架构](project-technical-document.md) · [演进时间轴](01-history.md)

### 042. 客户端在响应头到达前就断开，服务器如何发现？

`ManagedResponse` 同时等待请求执行、ASGI 的断连事件、主动取消与超时。断连后，它发出取消信号并取消代理任务，最后关闭上游响应和连接。由同一个响应对象监听整个生命周期，因此等待响应头的阶段也在覆盖范围内。[请求生命周期](../src/mm_infer/api/lifecycle.py)

### 043. 为什么 HTTP 连接关闭还要另外查询物理清理状态？

`transport_closed` 说明客户端连接已经结束。此时引擎可能还有在途前缀预取、CUDA 工作或辅助状态需要收尾。等运行时确认该请求的 Main、Base、Domain 状态已清理，查询结果才会出现 `cleanup_acknowledged=true`。[API 参考](openai-api-reference.md#打断重试与所有权) · [清理实现](../src/mm_infer/execution/cancellation.py)

### 044. DSX 正在同步 prefill 时怎样接收取消信号？

Gateway 用内部请求身份创建独立于同步前向通道的取消标记。DSX 在 chunk、层边界和部分后台工作处检查标记，发现后停止提交新工作。已提交的 CUDA 工作或正在进行的读取仍需收尾，所以物理清理延迟可能大于连接关闭延迟。[取消补丁](../patches/dsx/0001-cooperative-prefill-cancellation.patch) · [API 参考](openai-api-reference.md)

### 045. 一个 Completions 请求里有多个 prompt，怎样确认整批已清理？

Gateway 为批请求准备整组标识，各子请求按自己的索引记录物理清理。只有预期的每个子请求都确认后，整组查询才返回已清理。重复回执仍只算同一个子请求，取消前正常完成的子请求也要纳入整组判断。[取消实现](../src/mm_infer/execution/cancellation.py) · [批量取消测试](../tests/unit/test_native_cancellation.py)

### 046. 为什么重试生成请求时要换一个 `X-Request-Id`？

Gateway 用调用凭据和公共请求 ID 区分活跃请求、结束记录和取消所有权。在保留期内重用同一 ID 会返回 409，避免旧请求的迟到取消影响重试。查询或取消时需要沿用原凭据，未知请求与其他调用者的请求都返回 404。[请求生命周期](../src/mm_infer/api/lifecycle.py)

### 047. 遇到超时，响应头发送前后为什么会有不同表现？

响应头发送前，Gateway 仍能返回新的 HTTP 状态和 JSON 错误，超时用 504，主动取消用 409。流开始后状态码已经发出，只能结束不完整的流。两种情况都要把取消通知传到推理运行时。[请求生命周期](../src/mm_infer/api/lifecycle.py)

### 048. 怎样从客户端的一条失败请求追到具体 worker？

先用响应中的公共请求 ID 在 Gateway 日志中找到对应的 attempt 和内部 backend ID，再关联后端的入队、首次 dispatch、worker IPC、提交与终态记录。公共 ID 适合现场定位，具体执行尝试和批次子请求还要靠内部映射辨认。[请求日志说明](project-technical-document.md)

### 049. 如何验收这套 API 的封装质量？

用契约测试校验别名、错误码和预算，用同一输入对比 JSON 与 SSE 的正文和工具参数。再测流开始前断连、生成途中取消和批量清理回执。最后运行真实客户端的读文件、改代码、执行测试任务，检查实际文件与退出结果。[协议测试](../tests/unit/api/test_agent_protocols.py) · [客户端验收脚本](../tests/validation/validate_agent_clients.py)

### 050. GitHub 上有 API 源码，为什么同事仍连不上 `127.0.0.1:18130`？

`127.0.0.1` 指向发起连接的那台机器，默认配置将 Gateway 绑定在服务机器的回环地址。源码交付、本机进程监听、其他机器的网络可达性各有条件。跨机器访问应使用部署者提供的 Gateway 地址和凭据，再以实际推理请求验收。[当前基线与部署边界](03-current-system.md)

## 评测体系

### 051. 为什么这个项目要做三层评测？

数值层验证 Tokenizer 映射、概率质量和稀疏差分是否正确。任务层比较融合对通用任务和领域任务的影响。服务层检查请求能否以约定协议完成，以及并发、取消和长上下文时的表现。这三层的样本、指标和通过条件各自独立。[阶段回顾](06-work-review.md) · [现行验收](../tests/validation/README.md)

### 052. 怎样设计主模型与融合模型的公平对照？

把同一批题分别交给 Main-only 和 Fusion，固定主模型及量化版本、模板、提示词、采样参数、输出预算和评分脚本。记录每题的两份答案与实际路由。随机采样时按同一组种子重复生成，再按题汇总配对差异，保留种子之间的波动。[对照评测脚本](../src/mm_infer/maintenance/human_eval.py)

### 053. 怎么降低切分泄漏并让数据集可复现？

先按文档来源或题目生成规则分组，再切分开发集和留出集，对重复与近重复样本去重。融合权重和评分规则在开发集冻结。保存样本 ID、来源、数据与模板哈希，使评测者能复跑同一输入，也能追查同源材料落入两侧的风险。[阶段回顾](06-work-review.md) · [评测输入固化](../src/mm_infer/maintenance/human_eval.py)

### 054. 如何确认 Fusion 组确实发生了融合？

先核对请求是否进入融合路由，再按请求 ID 检查实际修正、空差分和回退。当前原生稀疏路径用 native 计数与规范提交记录交叉核对。要验证融合改变了某步选词，把修正前后放在同一前缀、同一约束和同一采样设置下比较。[原生验收说明](../tests/validation/README.md) · [实现与验收](implementation-summary.md)

### 055. 怎样用小词表测试跨 Tokenizer 概率映射？

枚举可行的辅助 token 路径，沿每条路径相乘条件概率，将映射到同一 Main token 的路径概率求和。把穷举结果作为参考，再检查实现的分布误差、质量守恒与未解析质量。这样能在确定性输入上定位重复计入和漏掉路径。[精确性测试](../tests/unit/phase3/test_phase3_exact_fidelity.py)

### 056. 项目当初怎么验证跨 Tokenizer 路径的计算开销？

Phase 3 在普通文本、代码、结构化内容和 Gas 领域四类各固定 20 条，在线运行 3 个种子，每条最多生成 32 步。记录每个 Main 步骤触发的辅助前向次数、候选覆盖、概率质量和前缀重建，观察开销集中在哪类输入。[阶段回顾](06-work-review.md)

### 057. 在线采样与 teacher forcing 分别测什么？

在线采样让主模型产生下一 token，再提交真实采样结果，能观察前缀分叉、辅助计算浪费和状态重建。Teacher forcing 逐步喂固定参考 token，让各方案始终在同一前缀上为同一目标打分，便于比较候选覆盖和 NLL。[固定前缀评测](../src/mm_infer/cli/phase3_base_single_eval.py)

### 058. 为什么交叉熵要与候选覆盖率一起报告？

若真实 token 在候选映射中的概率为零，该步的负对数似然趋于无穷。只在覆盖成功的样本上平均，会隐藏样本被排除的比例。Phase 3 的离线 Base 检查记录了约 54.1% 的目标覆盖率，同时给出覆盖样本上的条件交叉熵。[评分实现](../src/mm_infer/cli/phase3_base_single_eval.py)

### 059. 怎样正确评测融合模型的困惑度？

在相同参考 token 序列上逐步固定前缀，对最终融合分布计算目标 token 的负对数概率，再对 token 平均并取指数。归一化分母覆盖全词表，每个目标位置只计一次。当前 DSX 的外部 API 不接受 logprobs，严格计算需要引擎侧记录所需分数。[API 参数](openai-api-reference.md)

### 060. 领域训练材料的 PPL 下降能支持什么结论？

九月 Qwen 30B Phase 1 记录中，两份训练材料上的 PPL 从 5.462 降至 4.097，两份外部材料上从 5.538 升至 5.712。前者表明模型对这些训练材料的参考 token 赋予了更高概率。领域泛化需要更大的独立留出集以及任务级指标。

### 061. 数学准确率持平能说明通用能力保住了吗？

九月 Qwen 30B 的 300 道固定数学题上，两组各答对 251 题，各有 6 题只被其中一组答对。按题目家族做配对 bootstrap，差异的 95% 置信区间为 −2.67 至 +2.67 个百分点，满足报告采用的 5 个百分点非劣效界值。通用能力还需覆盖更多任务。

### 062. 结构化输出怎样测得比 JSON 解析更细？

分别统计 JSON 解析、字段与类型约束、任务要求的值和跨字段关系。九月 Qwen 30B 的 150 个提示约束用例中，两组均有 150 个通过结构检查、145 个通过字段内容检查。用例结果应记录首个失败层级，便于定位格式或内容错误。

### 063. 工具调用怎样区分格式和语义正确性？

格式层检查调用结构能否解析，语义层检查函数及参数是否满足题意。九月 Qwen 30B 的 250 条 BFCL 无解码约束对照中，协议通过率为 100.0% 和 99.6%，语义通过率为 90.0% 和 88.0%，顺序均为 Main-only、Fusion。

### 064. 怎样测试多轮工具调用真的完成任务？

用可重置的模拟工具定义初始状态、预期写入和允许的调用顺序。记录模型选的工具、参数、结果注入后的下一轮行为和最终状态，分别统计调用正确率与任务成功率。通过目录内容或测试结果自动断言最终状态，把模型自述留在诊断日志中。[真实客户端验证脚本](../tests/validation/validate_agent_clients.py)

### 065. 历史领域问答结果足以证明知识增强吗？

九月的 Qwen 30B 润滑脂问答用训练材料出题，无检索组平均评分约 89.57→91.77，有检索组约 93.57→92.66，两组的配对区间均跨零。检验领域知识泛化应当另外使用独立来源的留出题。

### 066. 怎样把领域判断能力与检索收益分开？

拟用无检索、固定证据、独立检索三组对照。前两组分别观察闭卷回答和同证据理解能力，独立检索组另记证据命中率及端到端任务分。将标准答案拆成可核对的事实和重大错误项，用统一规则评分并保存各题证据。

### 067. 怎样降低人工或模型裁判的评分偏差？

隐藏方案名，随机打乱答案顺序，用同一量表分开评事实、指令遵循和上下文连续性。对一部分样本交换展示顺序，由第二位评审独立复核分歧。历史评分采用过模型裁判，可用人工复评确认主要差异。[盲评脚本](../src/mm_infer/maintenance/human_eval.py)

### 068. 为什么模型效果比较要看配对置信区间？

同题产生两组结果，先算每题的分差，再对题目或同源题族进行配对 bootstrap，可以保留同题相关性并避免把同模板题当成独立证据。通用能力用预先定义的非劣效界值，领域提升用差值区间判断，同时报告样本量和点估计。

### 069. 当前长提示词的人评脚本怎么组织对照？

脚本按样本适用范围生成 Main-only、共享提示词、裁剪提示词和 SubQuery 对照。评阅前核对提示词视图、滚动事件与主序列提交计数，再导出匿名的 HTML 和 CSV。评阅者按事实、领域帮助、指令遵循、不确定性和连续性等维度评分。[人评脚本](../src/mm_infer/maintenance/human_eval.py)

### 070. 单个请求能生成答案，怎样进一步验证状态生命周期？

原生验收用两个提示各跑两轮，每轮生成 8 个 token。检查重复结果的一致性、是否产生有效融合步、open 和 terminal 是否配对，以及结束后辅助状态能否清理。HTTP 验收则覆盖 JSON 和 SSE，核对响应形式及 usage。[原生与 HTTP 验收](../tests/validation/README.md)

### 071. 256K 容量测试实际验证了什么？

现行记录用 255,984 个输入 token 加 16 个输出 token，检查请求可以跑完全长、usage 正确且 SSE 正常结束。若面试官追问长上下文质量，可以进一步安排不同位置的证据检索、跨段推理和多轮连续性，并用长度分桶报告。[长上下文验收](implementation-summary.md)

### 072. 真实 Agent 客户端验收和模拟 HTTP 请求有什么区别？

实际验收让 Codex、Claude Code、OpenCode 通过各自协议完成读取文件、修改文件和运行测试。脚本在独立临时目录中再检查落盘变化及单测结果。这个端到端用例覆盖客户端对流事件、工具参数和后续消息的实际处理。[Agent 验收](implementation-summary.md) · [验收脚本](../tests/validation/validate_agent_clients.py)

### 073. 取消请求的延迟应该测到哪里才算结束？

计时从主动取消或断开连接开始，到原请求结束且辅助状态完成回收。100 次现行验收覆盖两类触发方式，P95 约 7.97 秒，超过 5 秒目标。按阶段拆开看，8K prefill 取消接近 8 秒，decode 约 0.1–0.4 秒。[取消与回收记录](implementation-summary.md)

### 074. 如何让性能基准成为可复现的回归门槛？

锁定版本、权重、硬件和采样参数，明确预热、短长输入分桶、并发度与 prefix cache 条件。保留每次请求的 TTFT、逐 token 时间和完成状态，再比较吞吐、P95 延迟及失败率。同一环境的交替 A/B 能减少温度或其他负载带来的偏差。[基准脚本](../tests/validation/run_benchmark.py)

### 075. 面试中如何总结这套评测成果和适用范围？

分别给出配对任务成绩、数值精确性验证和服务验收实例。每组数据带上模型版本、样本、条件和指标。发布验收可检查质量回归、长请求状态、取消回收和客户端兼容性，领域泛化结论以独立留出集上的配对证据为准。[阶段回顾](06-work-review.md) · [现行验收](implementation-summary.md)

## vLLM 二次开发

### 076. DSX 和 llama.cpp 已经能做模型前向，项目为什么还保留 vLLM？

vLLM 仍负责接收推理请求、组织调度轮次、处理结构化生成约束，并把执行结果交给输出层。项目通过自定义 Executor 把这一轮实际模型执行交给 DSX 和 llama.cpp。DSX 运行生成模型，llama.cpp 运行两路辅助模型，项目代码把选出的 token 按 vLLM 的输出契约返回。[当前系统](03-current-system.md) · [Executor 实现](../src/mm_infer/llama_cpp/executor.py)

### 077. 原生 vLLM 的 EngineCore、Scheduler、Executor 和 GPUModelRunner 各做什么？

EngineCore 驱动迭代。Scheduler 算出本轮处理哪些请求、每个请求处理多少 token。Executor 把这一轮工作发给执行端。原生 GPUModelRunner 组织 GPU 输入、执行模型前向、计算 logits，并调用 sampler。EngineCore 取得结果后，再让 Scheduler 更新请求状态。这条链路决定了辅助任务从哪里发出、融合放在哪里、结果何时生效。[原生执行路径](04-vllm-collaboration-tutorial.md)

### 078. 项目早期和当前分别从哪一层接入融合？

早期保留 Main 的原生 vLLM GPUModelRunner，在 EngineCore 加请求与调度钩子，在 worker 的采样前插入 logits 修正。当前以 `LlamaCppExecutor` 接外部推理运行时，项目自己的 scheduler bridge 解释调度结果并返回 token。面试时先交代当前说的是哪个后端，再回答哪层计算 logits、哪层选词。[vLLM 改造教程](04-vllm-collaboration-tutorial.md) · [当前执行桥](../src/mm_infer/llama_cpp/scheduler_bridge.py)

### 079. 为什么辅助评分派发放在 `scheduler.schedule()` 之后、Main 执行之前？

调度完成后才有本轮的请求集合、已计算 token 数和新调度 token 数，可以据此绑定辅助工作与正确的前缀。此时 Main 前向尚未开始，辅助任务先交给后台执行，Main 前向就有机会与辅助评分重叠。融合时只收集本轮需要的结果。[EngineCore 派发补丁](../patches/vllm/0003-engine-phase1-lifecycle-dispatch-hooks.patch)

### 080. 为什么只给 sampler 加一个融合钩子还跑不成完整服务？

sampler 只能看到一次选词所需的数据。辅助会话还需要在请求加入时建立，随每轮调度接收前缀，在请求完成或取消时结束。项目在 EngineCore 增加请求建立、终止和调度入口，让辅助状态的生命周期由同一个推理请求驱动。[生命周期补丁](../patches/vllm/0003-engine-phase1-lifecycle-dispatch-hooks.patch) · [项目生命周期处理](../src/mm_infer/vllm_bridge/lifecycle_hook.py)

### 081. 早期项目在 GPUModelRunner 的什么位置改写 logits？

worker 已经算出这一轮的 logits，补丁先按需捕获原始分数，再调用融合钩子。融合完成后应用结构化输出的 grammar mask，然后进入原有 `_sample()`。例如 JSON 语法当前只允许闭括号时，即使某个普通单词的融合分数最高，也会被掩码屏蔽。[worker 补丁](../patches/vllm/0004-worker-phase1-fusion-commit-hooks.patch)

### 082. `patches/vllm/` 和 `src/mm_infer/vllm_bridge/` 都有 hook，它们如何分工？

补丁改动固定版本的 vLLM 源码，在合适的位置发出调用，并在 vLLM 包里放一层薄的接线模块。项目的 `vllm_bridge` 实现请求管理、派发、融合、分数捕获和提交逻辑。排查问题时可以从上游调用位置沿导入路径追到项目函数，结合开关确认调用是否启用。[补丁清单](../patches/vllm/README.md) · [vLLM 改造教程](04-vllm-collaboration-tutorial.md)

### 083. 为什么历史路径在 Scheduler 更新后才提交最终 token？

采样输出会再经过 EOS、停止规则和输出预算处理，Scheduler 生成的 `EngineCoreOutput.new_token_ids` 才代表这条路径最终接纳的 token。补丁把提交放到 `update_from_output()` 之后，辅助会话按这个序列推进，随后再处理结束状态。[最终提交补丁](../patches/vllm/0008-engine-final-canonical-commit-hook.patch)

### 084. 把最终提交移到 EngineCore 后，异步批次会出现什么等待环？

后继轮次在采样前需要上轮提交，才能得到正确的辅助前缀。如果 EngineCore 提前调度后继轮次，又在等待它的执行结果，提交上轮的代码便没有机会运行。补丁对有这种依赖的待处理批次先取回结果并发布提交，再安排依赖它的后继轮次。[批次队列处理](../patches/vllm/0008-engine-final-canonical-commit-hook.patch)

### 085. 为什么请求 ID、步骤号、dispatch ID 三者都需要？

请求 ID 区分 A 和 B。步骤号区分同一请求的各轮前缀。dispatch ID 区分同一步的不同派发，迟到结果只能写回原来的派发记录。版本化存储先预留对应键，结果发布和读取都按键进行。扩展路径还把 revision、view 等信息加进键。[版本化差分存储](../src/mm_infer/main/async_diff.py)

### 086. batch 从 `[A, B]` 变成 `[B]` 时，如何防止把 A 的差分加到 B？

行号只在当前批次内有意义。worker 用当轮的请求 ID 对齐 logits 行和辅助结果，输出再携带 `req_ids` 与 `req_id_to_index` 供 Scheduler 回填。A 在上轮的第 0 行，B 在本轮也位于第 0 行，按当前请求身份查找才能使用 B 的差分。[采样前行绑定](../patches/vllm/0004-worker-phase1-fusion-commit-hooks.patch) · [执行桥输出](../src/mm_infer/llama_cpp/scheduler_bridge.py)

### 087. `NewRequestData` 为什么要新增两种 prefix cache 计数？

补丁让原生调度输出分别携带本地 prefix cache 和外部 prefix cache 命中的 token 数。辅助派发可以用这些数据核对 Main 的调度进度，再结合辅助引擎自己的状态决定需要前进多少。字段传的是计数，模型的物理 KV 由各自的执行引擎管理。[缓存元数据补丁](../patches/vllm/0002-scheduler-prefix-cache-metadata.patch)

### 088. vLLM 的连续批处理和单个请求的三模型并行如何区分？

连续批处理允许请求在每轮调度边界进入或退出当前批次。三模型并行是同一请求、同一前缀上多路计算的时间重叠。前者关心多请求吞吐和公平性，后者直接影响该请求的单步延迟。要证明当前部署的并发吞吐收益，需要单独测试不同并发下的总输出 token/s、延迟和完成率。[调度教程](04-vllm-collaboration-tutorial.md) · [性能教程](05-dsx-llama-speed-tutorial.md)

### 089. vLLM chunked prefill 和 DSX 的内部 prefill chunk 是一回事吗？

vLLM 的 chunked prefill 会把一个 prompt 拆进多个调度轮次，允许调度器安排其他请求。当前 native bridge 要求它接到的 prefill 调度覆盖整个前缀。DSX 收到前缀后仍可在 worker 内按配置分块计算，当前配置的 chunk 大小是 4096 token。[vLLM 调度说明](https://docs.vllm.ai/en/latest/configuration/optimization/) · [执行桥校验](../src/mm_infer/llama_cpp/scheduler_bridge.py) · [当前系统](03-current-system.md)

### 090. 当前自定义 Executor 怎样向 vLLM 表达 KV 缓存所有权？

`LlamaCppExecutor.get_kv_cache_specs()` 返回 `[{}]`，`determine_available_memory()` 返回 `[0]`，它也不在 `initialize_from_config()` 里分配物理缓存。DSX 与 llama.cpp worker 自己分配和回收 KV。vLLM 仍维护请求和调度进度，执行桥要确保这些逻辑进度与 worker 状态对齐。[Executor 实现](../src/mm_infer/llama_cpp/executor.py) · [执行桥实现](../src/mm_infer/llama_cpp/scheduler_bridge.py)

### 091. 执行桥怎样判断本轮只推进 prefill，还是需要产出 token？

它把 `num_computed_tokens` 加上本轮新调度量，得到请求本轮实际处理到的前缀位置。如果这个位置小于前缀总长度，通用分支只推进计算并返回空 token 行。只有前缀处理完毕才调用评分路径。当前 native 分支会明确拒绝未覆盖完整前缀的调度。[前缀进度实现](../src/mm_infer/llama_cpp/scheduler_bridge.py)

### 092. 外部引擎已经选出 token，为什么还要构造 `ModelRunnerOutput`？

这就是 vLLM Scheduler 消费执行结果的接口。执行桥返回请求顺序、请求 ID 到行号的映射，以及每个请求本轮产出的 token ID。Scheduler 能继续按原协议推进请求和产出结果，项目也可以在执行层替换模型引擎。[输出接口适配](../src/mm_infer/llama_cpp/scheduler_bridge.py)

### 093. 为什么当前 Executor 返回了 `Future`，却关闭了 vLLM 异步调度？

EngineCore 通过 `Future.result()` 读取执行结果。当前稀疏路径在一个调度轮次内完成选词和提交，再返回已经完成的 `Future`，从而满足调用接口并约束轮次顺序。这个顺序约束允许 DSX 和辅助 worker 在轮次内部重叠执行。[Executor 实现](../src/mm_infer/llama_cpp/executor.py)

### 094. 当前 Executor 怎么保证融合结果符合 JSON Schema 等语法约束？

vLLM 在 `execute_model()` 后构造本轮 grammar mask。带约束的请求先保存调度结果，等 `sample_tokens()` 收到掩码，再把它交给执行桥完成融合选词。这样提交的 token 已经满足本轮语法要求。[结构化采样适配](../src/mm_infer/llama_cpp/executor.py)

### 095. 一个异步辅助请求失败，为什么不会把整批请求都结束？

早期 EngineCore 补丁在处理模型输出前收集失败请求 ID，通过 Scheduler 把对应请求置为 `FINISHED_ERROR`，再按客户端返回错误输出。处理粒度是请求，批内其他请求继续走各自的状态更新。面试可举 A 超时、B 同批正常完成的故障注入用例。[请求错误隔离补丁](../patches/vllm/0006-engine-request-error-isolation.patch)

### 096. 原生 vLLM 的 `logprobs=k` 能直接给融合模型要的分数吗？

常用的 `logprobs=k` 提供输出位置的有限候选对数概率，并包含实际选中的 token。原始 logits 则是模型在采样前对词表各项的分数。如果目标是复用辅助前向对某个候选的精确分数，可以在 logits 仍可访问时按候选索引取值，或者让执行端显式提供所需分数。项目补丁在 worker 里提供原始捕获和驻留入口。[捕获补丁](../patches/vllm/0004-worker-phase1-fusion-commit-hooks.patch) · [驻留补丁](../patches/vllm/0005-sampler-resident-logits-hook.patch)

### 097. 怎样确认正在运行的 vLLM 含有项目补丁？

先确认服务进程使用的 Python 环境和实际加载的 vLLM 路径，再按运行时 lock 核对固定上游版本、制品和安装文件。项目清单记录补丁顺序与哈希，安装契约检查关键入口。入口存在后还需用配置和行为用例验证对应钩子确实生效。[运行环境说明](vllm-environment.md) · [安装契约测试](../tests/contract/test_vllm_install_contract.py)

### 098. 如果升级 vLLM 版本，你会优先检查哪些接口？

先重放补丁，检查 SchedulerOutput 字段、采样调用顺序、结构化掩码形成时机、Executor 返回值和终态输出。再运行关闭融合的回归、打开融合的确定性用例、交错请求和取消测试。确认后重建 wheel 并同步更新清单与运行时 lock。[补丁维护说明](../patches/vllm/README.md) · [运行时锁](../configs/locks/vllm-runtime.json)

### 099. 给你一个最小测试环境，怎样验证融合插入位置正确？

构造 Main 中 A 得分 3、B 得分 2 的样例，让辅助差分给 B 加 2。先检查关闭融合选择 A，开启融合选择 B，再让语法掩码禁止 B，期望重新选择 A。最后核对提交序列、客户端输出和下一步使用的前缀一致，用交错运行的第二个请求检验行号重排。[worker 融合补丁](../patches/vllm/0004-worker-phase1-fusion-commit-hooks.patch) · [提交测试](../tests/unit/vllm_bridge/test_commit_hook.py)

### 100. 面试白板上，如何从原生生成流程讲到这个项目的二次开发？

先画出 vLLM 的一轮调度、前向、选词、状态更新。再把辅助评分接到调度之后、Main 前向之前，在选词前汇合分数，并在最终 token 确定后推进辅助状态。最后标出当前的引擎边界，vLLM 调度通过自定义 Executor 接 DSX 和 llama.cpp，执行桥把结果转换成 vLLM 能消费的输出。用两个交错请求说明为什么每个结果都要绑定到自己的前缀和调度轮次。[vLLM 改造教程](04-vllm-collaboration-tutorial.md) · [当前系统](03-current-system.md)
