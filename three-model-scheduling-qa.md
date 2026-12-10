# 三模型协同推理调度问答

本文沿同一条生成请求，对照原生 vLLM、同 Tokenizer 的 Phase 1、独立 gRPC 服务版 Phase 3，以及当前 vLLM + DSX + llama.cpp 部署。Main 决定最终输出，Base 和 Domain 的评分用于计算领域差分。每张图以一次常规生成轮次为例，省略与主链路无关的分支。

## 1. 原生 vLLM 如何处理请求

### Q1. 用户请求经过 Gateway 后，接下来谁负责什么？

```text
用户 → Gateway ──HTTP──→ vLLM API Server
                              ↓ 聊天模板、分词
                       EngineCore.add_request()
                              ↓ 入队
                       Scheduler.schedule()
                              ↓ SchedulerOutput
                       Executor.execute_model()
                              ↓
                       GPU Worker / ModelRunner
                         执行前向，到生成位置后采样
                              ↓ ModelRunnerOutput
                       Scheduler.update_from_output()
                              ├─ 尚未结束 → 继续调度
                              └─ 输出 → API Server → Gateway → 用户
```

Gateway 是项目的 HTTP 转发层。EngineCore 组织循环，Scheduler 选择本轮请求、计算预算和调度进度，Executor 把调度结果交给执行端，Worker 中的 ModelRunner 管理实际模型计算。返回结果后，Scheduler 更新请求并处理 EOS、停止条件和输出长度。只处理 prompt 中间一段的轮次可以没有输出 token。[原生执行链](04-vllm-collaboration-tutorial.md)

### Q2. Scheduler、Executor、Worker 和 dispatch 分别是什么？

| 名称 | 具体职责 |
| --- | --- |
| Scheduler | 决定本轮安排哪些请求、各推进多少 token |
| Executor | 接收 `SchedulerOutput`，组织模型执行并提供结果接口 |
| Worker / ModelRunner | 执行前向、读取或更新物理模型状态，在适用的路径上采样 |
| 项目的辅助 dispatch | 在 EngineCore 调度之后发起辅助评分，把结果关联到这次请求和轮次 |

一次调用可以涵盖多个请求，因此辅助结果还需要按请求和本轮派发身份对应到 logits 行。[调度派发与绑定](04-vllm-collaboration-tutorial.md)

### Q3. vLLM Worker 能拆出来单独使用吗？

代码层可以调用 Worker，调用方需要准备执行环境、模型、缓存和调度输入。日常调用 `vllm.LLM(...).generate()` 时，整个引擎负责这些工作，包括调度、前向和采样。应用可以直接使用这个 Python 接口，无须额外启动 HTTP API Server。[辅助端的引擎初始化及调用](../src/mm_infer/domain/dual_vllm_runner.py)

## 2. Phase 1 同 Tokenizer 协同

### Q4. 早期到底启动了几个 vLLM 引擎？

Main 有一套完整的 vLLM 引擎。Domain Service 内部为 Base 和 Domain 分别创建 `vllm.LLM` 实例，两个实例各有自己的调度、执行和采样链路。Domain Service 是辅助侧的一个 gRPC 入口，内部负责协调两个实例。[辅助端实现](../src/mm_infer/domain/dual_vllm_runner.py)

### Q5. 一步生成怎么跑？源码加了哪些钩子？

```text
用户 → Gateway ──HTTP──→ Main vLLM API → EngineCore
                                             └─ 请求加入 → gRPC OpenRequest

Scheduler.schedule()
  ↓
辅助 dispatch ──gRPC──→ 独立 Domain Service
  │                        ├─ Base vllm.LLM   → 候选评分
  │                        └─ Domain vllm.LLM → 候选评分
  │                                  ↓
  │                      同词表稀疏差分 ──────┐
  └─ 原生 Executor → Main GPU worker → logits ┼→ 融合 → 采样
                                               ↓
                                  Scheduler 确认输出 token
                                      ├─ 提交给辅助会话
                                      └─ 经 Gateway 返回用户
```

提速后的异步版本从调度钩子发出辅助任务，Main 可同时前向，到采样前才等待这一轮的差分。Worker 的采样前钩子把差分加到对应 logits 上。Scheduler 处理停止条件后，EngineCore 再把实际接纳的 token 提交给辅助会话。生命周期钩子还处理正常结束和取消。钩子负责接入原生执行路径，具体的通信、融合与状态同步主要由项目代码实现。[调度与生命周期补丁](../patches/vllm/0003-engine-phase1-lifecycle-dispatch-hooks.patch) · [采样前补丁](../patches/vllm/0004-worker-phase1-fusion-commit-hooks.patch) · [最终提交补丁](../patches/vllm/0008-engine-final-canonical-commit-hook.patch)

### Q6. 辅助引擎也采样，采出的 token 有什么用？

辅助端通过 `generate()` 取得候选分数，返回给 Main 的是用这些分数计算出的差分。假设 Base 内部选了 A，Domain 选了 B，Main 融合后最终选了 C，下一轮两路辅助侧的规范前缀都以 C 为准。三路共用 token ID 的语义，所以 Phase 1 可以直接同步这个 ID。[辅助评分实现](../src/mm_infer/domain/dual_vllm_runner.py) · [最终提交补丁](../patches/vllm/0008-engine-final-canonical-commit-hook.patch)

### Q7. gRPC 能调用服务中的某个函数吗？没有提示词，进程如何运行？

Main 能调用 Domain Service 事先注册在 gRPC 协议中的方法。请求到达后，服务执行对应的处理函数。例如 `OpenRequest` 建立一条协同会话，推进轮次的调用触发本轮评分。RPC 是请求之间的通信边界，会话是服务中一条请求对应的状态。

服务启动时初始化模型并监听端口。没有提示词时，服务器等待请求，已经加载的模型可以继续驻留在显存里。收到评分任务才执行对应前向。服务进程中途退出时，后续 RPC 会失败，原来保存在该进程里的会话也随之丢失。[早期服务链路](04-vllm-collaboration-tutorial.md)

## 3. Phase 3 跨 Tokenizer 协同

### Q8. Phase 3 的 gRPC 版本多了哪些步骤？

```text
用户 → Gateway ──HTTP──→ Main vLLM API → EngineCore
                                             └─ gRPC OpenRequest

Scheduler.schedule() → 辅助 dispatch
  ├─ gRPC AdvanceBatch → 独立 Domain Service
  │      上轮确认的 Main token（首轮为空）+ 本轮计算目标
  │         ↓
  │      更新已确认的字节前缀 → 用辅助 Tokenizer 构造候选树
  │         ├─ Base   → 候选路径评分
  │         └─ Domain → 候选路径评分
  │                    ↓
  │      概率质量映射到 Main token ID → 返回映射结果
  │                                             ↓
  └─ 原生 Executor → Main GPU worker → logits → 形成差分、融合、采样
                                                       ↓
                                          Scheduler 确认 Main token
                                            ├─ 供下一轮提交
                                            └─ 经 Gateway 返回用户
```

这里以独立 Domain Service 的跨词表部署为例。协议 v3 可把上轮实际接纳的 token 和本轮目标放进同一条 `AdvanceBatch`，结束时也可通过终态条目提交尾部 token。部分历史协议把推进一步与提交拆为不同 RPC，读日志时应先核对版本。[数据面协议](../proto/domain_data_plane.proto) · [跨词表与状态](02-how-it-works.md)

### Q9. 为什么必须同步字节？遇到辅助 token 的中间边界怎么处理？

假设 Main 的一个 token 对应字节串 `abc`，辅助侧可以用 `[ab, c]` 或 `[a, bc]` 表示。评分时，一条路径内乘各步条件概率，多条路径落到同一 Main 候选时加总其概率质量。候选前缀重叠由候选树的归属规则处理。两路概率映射回 Main 词表后，从两侧有有效分数的候选计算稀疏对数差分。

提交只推进 Main 确认的字节内容。若它恰好落在一个辅助 token 中间，当前原生实现可保留最后确认的辅助前缀和尾部字节，丢弃失效的候选树，到下一轮重建。[候选树转换](../src/mm_infer/phase3_validation/converter.py) · [差分构造](../src/mm_infer/main/fusion.py) · [跨词表提交](../src/mm_infer/domain/phase3_hub.py)

### Q10. KV cache 和 prefix cache 是谁管？Phase 1、Phase 3 有什么区别？

| | 对齐的内容 | 缓存如何推进 |
| --- | --- | --- |
| Phase 1 | Main 确认的 token ID | 同一 ID 分别进入三个引擎，各模型计算自己的 KV |
| Phase 3 | Main 确认的字节前缀 | 先投影到辅助 Tokenizer，各模型按自己的 token 位置更新 KV 和模型状态 |
| 当前外部引擎部署 | 请求、调度进度和已确认的 Main token | vLLM 管逻辑进度，DSX 和两个 llama.cpp worker 管各自的物理缓存 |

KV 由各模型用自己的权重逐层计算。即使输入 ID 相同，三个模型还是各自计算和持有 KV。Prefix cache 是复用已经算过的前缀 KV 的机制，每路各自查找和命中。历史 vLLM 补丁传递的是缓存命中数量等元数据。当前部署里，DSX 仍在同一请求内增量复用自己的 KV，vLLM 的 prefix caching 和 DSX 跨请求 KV 复用关闭。[缓存进度元数据](../patches/vllm/0002-scheduler-prefix-cache-metadata.patch) · [当前缓存配置](05-dsx-llama-speed-tutorial.md)

## 4. 当前 vLLM、DSX、llama.cpp 协同

### Q11. 当前方案从 Gateway 到输出怎么跑？

```text
用户 → Gateway ──HTTP──→ vLLM API → EngineCore
                                       ├─ 打开进程内的辅助会话
                                       └─ 提前派发 DSX 的前缀准备

Scheduler.schedule()
  ↓ SchedulerOutput
EngineCore 的辅助 dispatch → 同进程 DomainRuntime
  │                            ├─ 本机 IPC → llama.cpp Base 子进程
  │                            └─ 本机 IPC → llama.cpp Domain 子进程
  │                                      ↓
  │                            候选树评分、映射并发布差分
  ↓
LlamaCppExecutor → SchedulerBridge → 协同后端
  ├─ 收集本轮差分和 DSX 前缀准备结果
  ├─ 本机 IPC → DSX Main 子进程 → 读取候选分数
  └─ 融合并选词
  ↓ ModelRunnerOutput
Scheduler.update_from_output() → EngineCore 提交实际接纳的 token
  ├─ 下一轮使用已提交前缀
  └─ vLLM API → Gateway → 用户
```

结构化生成请求通过 `sample_tokens()` 接收语法掩码后完成选词。常规路径读取少量 Main 候选分数，赢家无法确定时，从同一次前向保留的全词表分数进行确认。[当前进程拓扑](project-technical-document.md) · [Executor](../src/mm_infer/llama_cpp/executor.py) · [结果回传](../src/mm_infer/llama_cpp/scheduler_bridge.py) · [选词与回退](../src/mm_infer/llama_cpp/native_backend.py)

### Q12. 为什么需要自定义 Executor？只改 Main 就够了吗？

沿用默认 Executor 和 GPU Worker 时，Main 的前向会走 vLLM 自己的模型执行链。早期只需在这条链的采样前接入辅助差分。现在 Main 的前向和物理状态由 DSX 管理，项目必须有一层把 vLLM 的调度元数据转换为外部引擎操作，并把最终 token 包装成 Scheduler 能处理的 `ModelRunnerOutput`。

项目通过 `distributed_executor_backend` 接入自定义 Executor 类，同时保留调度、生命周期和提交相关的源码钩子。也可以在更低的 Worker 或 ModelRunner 层实现同样的外部引擎接口。当前只有承接 Main 的 vLLM 实例配置自定义 Executor，两个辅助模型各由一个 llama.cpp worker 执行，由项目协同层安排候选树评分及状态更新。[启动配置](../src/mm_infer/cli/main.py) · [自定义 Executor](../src/mm_infer/llama_cpp/executor.py)

### Q13. 什么是 DomainRuntime？为什么可以省掉独立的 Domain Service？

`DomainRuntime` 是管理辅助会话的 Python 类。它按请求 ID 保存会话状态，在每轮接收计算目标，协调 Base 和 Domain 的评分，并根据 Main 确认的 token 推进辅助前缀。当前部署在 vLLM EngineCore 进程内创建这个类的实例。[DomainRuntime 实现](../src/mm_infer/domain/runtime.py) · [当前进程拓扑](project-technical-document.md)

以打开辅助会话为例，早期 Main 发出 `OpenRequest` gRPC 请求，由独立的 Domain Service 接收并建立会话。当前 Main 的钩子通过进程内调用打开会话。到了评分轮次，协调层通过本机管道向常驻的 Base 和 Domain 子进程发命令。两个 llama.cpp worker 收到命令才执行前向，并各自管理模型缓存。[早期服务链路](04-vllm-collaboration-tutorial.md) · [进程内调用](../src/mm_infer/llama_cpp/native_backend.py) · [辅助 worker 通信](../src/mm_infer/llama_cpp/native_worker.py)

```text
早期   Main 进程 ──gRPC──→ 独立 Domain Service ──→ 两个 vLLM 辅助引擎

当前   [EngineCore 进程：Main 钩子 ──进程内调用──→ DomainRuntime]
                                                    ├─ 本机管道 → Base llama.cpp 子进程
                                                    └─ 本机管道 → Domain llama.cpp 子进程
```

同机部署时，把协调逻辑放进 EngineCore 可以省去 Main 与协调层之间逐轮的 gRPC 往返。协调层的位置与推理引擎的选择可以独立决定，例如独立的 Domain Service 也可以调用两个 llama.cpp worker。当前注册和健康状态仍由 ControlPlane 管理。[进程边界与通信](project-technical-document.md)

### Q14. 哪些工作能并行，哪些必须等？

同一轮内，DSX 可提前准备本请求的前缀，两路 llama.cpp 可并发评分。融合要等该轮需要的结果。下一轮须以本轮实际接纳的 token 为前缀，因此轮次之间有提交依赖。两个辅助 worker 即使同时收到任务，也可能因为共用 GPU 而互相争用资源，排查时要结合各路时间线。[前缀预取与性能诊断](05-dsx-llama-speed-tutorial.md)

### Q15. 一次真实的协同提速是怎么定位的？

历史短窗测试中，保守的 llama.cpp 树评分为隔离兄弟分支而反复重放前缀，每个辅助模型在一次 64-token 请求里约做 1,110 次前向。直接复制序列并使用较大的微批曾产生分支分数误差。修复采用独立的父分支状态、经过验证的 `seq_cp`、`n_ubatch=1` 及有限序列槽位分块。提交 `2a08dbd` 的直连对照记录为 **4.1690 → 15.2778 token/s**，十轮 64-token 输出序列与保守重放基线一致。这个数字对应直接调用引擎的固定短窗基准。[分支复用与测试口径](05-dsx-llama-speed-tutorial.md) · [序列槽位分块](../src/mm_infer/llama_cpp/native_worker.cpp)
