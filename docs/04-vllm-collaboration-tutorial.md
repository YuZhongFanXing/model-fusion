# 从 vLLM 源码到三模型协同推理 API

[返回 README](../README.md) · [项目总览](00-overview.md) · [现有融合机制](02-how-it-works.md)

这篇教程回答一个具体问题：**同一 Tokenizer 下，如何从 vLLM 的单模型生成流程，走到可并发调用的三模型协同推理 API？**先看 vLLM 原本怎样生成一个 token，再接通辅助评分、并行调度、请求隔离和对外接口。单请求连续生成只是中间验收点。文中的小数组和函数草图是教学示例；带文件链接的补丁与函数才是仓库中的实际实现。

源码基准是项目锁定的 vLLM commit [`92879e12b`](https://github.com/vllm-project/vllm/tree/92879e12ba130e12bcc2728939eba86b2644122f)。本仓库保存的是[有序补丁](../patches/vllm/README.md)和项目代码，并未把完整的上游 vLLM 源码复制进来。当前代码快照还包含后续 DSX 与跨 Tokenizer 路径；本教程只追踪同 Tokenizer 的 Phase 1 服务链路。后文的并行优化有独立实现条件，不能从基础补丁推断它已默认开启。

## 先画出原生的一步生成

按下面顺序打开固定版本的上游源码：

| 上游文件 | 先找什么 | 在本教程中的作用 |
| --- | --- | --- |
| [`vllm/v1/engine/core.py`](https://github.com/vllm-project/vllm/blob/92879e12ba130e12bcc2728939eba86b2644122f/vllm/v1/engine/core.py) | `add_request`、`scheduler.schedule()`、`model_executor.execute_model()`、`scheduler.update_from_output()` | 请求何时进入、当前轮何时开始与结束 |
| [`vllm/v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/92879e12ba130e12bcc2728939eba86b2644122f/vllm/v1/core/sched/scheduler.py) | `schedule()` | 决定本轮处理哪些请求及多少 token |
| [`vllm/v1/worker/gpu_model_runner.py`](https://github.com/vllm-project/vllm/blob/92879e12ba130e12bcc2728939eba86b2644122f/vllm/v1/worker/gpu_model_runner.py) | `compute_logits`、`_sample`、`_update_states_after_model_execute` | Main 前向产生 logits，采样器选择 token |
| [`vllm/v1/sample/sampler.py`](https://github.com/vllm-project/vllm/blob/92879e12ba130e12bcc2728939eba86b2644122f/vllm/v1/sample/sampler.py) | `Sampler` | 接收 logits 并执行采样；第一轮练习使用贪心 |

一轮的简化调用链是：

```text
EngineCore 接收请求
  → Scheduler 选出本轮请求
  → Executor 调用 GPUModelRunner 做 Main 前向
  → GPUModelRunner 得到 logits，应用约束，再调用 sampler
  → EngineCore 让 Scheduler 处理模型输出，产生最终新增 token
```

这里有两个不同的时间点：**采样前**有整行 logits，可以改变选词；**调度结果处理后**才能知道最终向外提交了哪些 token。后面会分别在这两个点接入融合与状态提交。

## 第一步：先建立三路相同的前缀

假定三个模型共用同一 token ID 语义。给定已提交的前缀 `P = [p0, p1, ...]`，本轮三个模型都必须对 **同一个 `P`** 计算“下一个 token”的分数。Base 与 Domain 是评分者，不各自生成一段将要输出的文本；Main 是唯一的选词者。

在未修改的 `core.py` 中，请求进入后只会成为 vLLM 自己的请求。本项目的[补丁 `0003`](../patches/vllm/0003-engine-phase1-lifecycle-dispatch-hooks.patch)在 `EngineCore.add_request` 附近增加 `maybe_open_phase1_request_session(request, vllm_config)`。新增文件 `vllm/v1/engine/mm_infer_phase1_hook.py` 再把调用交给项目的 [`open_from_vllm`](../src/mm_infer/vllm_bridge/lifecycle_hook.py)。项目侧的 [`open_from_engine_request`](../src/mm_infer/main/lifecycle.py)取出 `request_id`、`prompt_token_ids` 和 tokenizer 标识，建立辅助会话。

```python
# vllm/v1/engine/core.py：补丁前后相邻的关键调用
req = Request.from_engine_core_request(request, self.request_block_hasher)
maybe_open_phase1_request_session(request=request, vllm_config=self.vllm_config)  # 新增
# 接下来 vLLM 继续处理这个 req
```

```text
上游改动：vllm/v1/engine/core.py
原位置：创建 vLLM Request 后
新增调用：maybe_open_phase1_request_session(...)
新增文件：vllm/v1/engine/mm_infer_phase1_hook.py
项目侧：src/mm_infer/vllm_bridge/lifecycle_hook.py → main/lifecycle.py
```

先用一个请求做练习：记录 Main、Base、Domain 收到的 token ID 列表，逐项比较。仅比较解码后的文本不够，因为不同 token 序列也可能显示为相同文本。此处不讨论不同 Tokenizer 的转换。

## 第二步：调度后启动三路当前步计算

`EngineCore` 在 `scheduler.schedule()` 之后知道本轮有哪些请求，随后调用 Main 的 `model_executor.execute_model()`。这是发起辅助评分的时机：[补丁 `0003`](../patches/vllm/0003-engine-phase1-lifecycle-dispatch-hooks.patch)在两者之间插入 `maybe_register_phase1_step_dispatch(scheduler_output)`，对应项目的 [`dispatch_hook.register_from_vllm`](../src/mm_infer/vllm_bridge/dispatch_hook.py)。补丁覆盖了 EngineCore 的普通执行与批队列执行两条调度路径。

```python
# vllm/v1/engine/core.py：真实补丁的调用顺序
scheduler_output = self.scheduler.schedule()
maybe_register_phase1_step_dispatch(scheduler_output=scheduler_output)  # 新增
future = self.model_executor.execute_model(scheduler_output, non_block=True)
```

```python
# 教学结构，省略 vLLM 的批处理、进程通信和错误处理
scheduler_output = scheduler.schedule()
start_base_score(request_id, step_id, P)    # 发起后立即返回
start_domain_score(request_id, step_id, P)  # 发起后立即返回
main_future = model_executor.execute_model(scheduler_output)
```

真正的“三路并行”要求 Base 与 Domain 的任务也互相重叠，并且 Main 不在启动它们后立即等待。若在 `execute_model()` 之前等待差分，Main 前向仍排在辅助计算后面。三路引擎可以在独立进程和设备上工作；把任务提交到线程池本身不保证同一块 GPU 上的计算一定重叠。

**源码对照时注意实现层级。**`0003` 只给 vLLM 增加 dispatch 插入点，并不自动使 Base、Domain 并行。本仓库保留的 [`DualVllmTrigger.run_forward`](../src/mm_infer/domain/dual_vllm_runner.py)先调用 Base、再调用 Domain，不能拿它证明三路前向已经同时运行。这里的两个 `start_*_score` 是并行方案的教学草图；项目的实际异步调度和辅助执行要分别看桥接层与所选 runner。

为了避免拿错轮次，发出的评分任务至少要附上 `request_id` 与 `step_id`。真实桥接还用 `dispatch_id` 区分同一步的调度尝试。这个键用于取回结果；不能把“最新到达的一份差分”直接交给任意正在采样的请求。

## 第三步：取得辅助分数，再在 Main 采样前融合

### 辅助模型要返回什么

第一轮数值练习可以设想 Base、Domain 各返回一整行与 Main 词表对齐的 logits。vLLM 高层 `LLM.generate(logprobs=k)` 返回的是有限候选的**对数概率**及它自己的采样输出，不能把这些值冒充完整词表 logits。若要做真正的全词表评分接口，需要在辅助模型产生 logits 的 worker 边界取得该行数据，并通过进程间接口交给融合方。

[补丁 `0004`](../patches/vllm/0004-worker-phase1-fusion-commit-hooks.patch)在 `vllm/v1/worker/gpu_model_runner.py` 得到 logits 后增加原始分数捕获钩子；新建的 `vllm/v1/worker/mm_infer_phase1_hook.py` 将调用导向项目的 [`logits_capture_hook.py`](../src/mm_infer/vllm_bridge/logits_capture_hook.py)。**仓库中的这个捕获实现默认只截取 top-k（默认 4）**，并不是上述全词表评分接口。教学示例中的全词表数组只用于先看清融合与采样的关系。

### Main 在哪个点等待

同一个[补丁 `0004`](../patches/vllm/0004-worker-phase1-fusion-commit-hooks.patch)还在 `GPUModelRunner` 得到 Main logits 后、应用结构化输出 mask 和调用 `_sample()` 之前插入 `maybe_apply_phase1_pre_sampling_fusion(...)`。它转入项目的 [`fusion_hook.apply_from_vllm`](../src/mm_infer/vllm_bridge/fusion_hook.py)，按当前批次的请求找到对应差分。Main 即使先完成前向，也只在这个采样边界等待辅助结果；分数未齐时不能先采出 token 再补改输出。

```python
# vllm/v1/worker/gpu_model_runner.py：采样附近的调用顺序
logits = maybe_apply_phase1_pre_sampling_fusion(
    scheduler_output=scheduler_output,
    input_batch=self.input_batch,
    logits=logits,
)
# 原有的 grammar mask 处理仍在这里
sampler_output = self._sample(logits, spec_decode_metadata)
```

```text
上游改动：vllm/v1/worker/gpu_model_runner.py
原位置：得到 logits → 应用 grammar mask → _sample(logits, ...)
新增调用：得到 logits → 捕获/融合 hook → grammar mask → _sample
新增文件：vllm/v1/worker/mm_infer_phase1_hook.py
项目侧：src/mm_infer/vllm_bridge/fusion_hook.py
```

用三个虚构 token 做一次可手算的练习。下列 Python 代码不依赖 vLLM 或模型权重：

```python
main = [2.0, 1.5, 0.2]
base = [1.0, 2.0, 0.0]
domain = [0.5, 3.0, 0.0]
weight = 1.0
fused = [m + weight * (d - b) for m, d, b in zip(main, domain, base)]
token = max(range(len(fused)), key=fused.__getitem__)
assert fused == [1.5, 2.5, 0.2] and token == 1
```

Main 原本会选 token `0`，融合后选 token `1`。这里使用完整词表，所以 `domain_logits - base_logits` 与 `log_softmax(domain) - log_softmax(base)` 只相差一个对**所有** token 相同的常数；全部 token 都修正时，贪心结果不变。只改部分 token 时，这个常数不再同时作用于未改的 Main token，不能把这条等价关系照搬到稀疏融合。

真实 vLLM worker 还可能把多个请求放在一个 batch 中。融合时必须先把 `request_id` 映射到**本轮 logits 的正确行**，再应用对应差分；绝不能假设不同进程里的列表顺序天然一致。教学例子只有一行，因此暂时看不到这个问题。

## 第四步：把最终 token 交回辅助模型

采样器选出的 token 是候选结果，调度器还会处理 EOS、stop、最大输出长度等终止条件。当前仓库最终采用[补丁 `0008`](../patches/vllm/0008-engine-final-canonical-commit-hook.patch)：在 `vllm/v1/engine/core.py` 的 `scheduler.update_from_output()` **之后**发布 `EngineCoreOutput.new_token_ids`。项目的 [`commit_hook.publish_final_from_vllm`](../src/mm_infer/vllm_bridge/commit_hook.py)据此构造规范提交事件，并按请求记录本轮实际新增的 token。

```python
# vllm/v1/engine/core.py：补丁后的关键顺序
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
for outputs in engine_core_outputs.values():
    maybe_publish_phase1_canonical_commits(  # 新增
        scheduler_output=scheduler_output, engine_core_outputs=outputs
    )
    maybe_finish_phase1_request_sessions(engine_core_outputs=outputs)
```

```text
上游改动：vllm/v1/engine/core.py
原位置：scheduler.update_from_output(...) → 返回 EngineCore 输出
新增调用：update_from_output(...) → publish canonical commits → finish hook
新增文件中的入口：vllm/v1/engine/mm_infer_phase1_hook.py
项目侧：src/mm_infer/vllm_bridge/commit_hook.py
```

补丁 `0004` 的早期形态曾在 `GPUModelRunner` 采样后发布 token；按本仓库补丁顺序应用时，`0008` 会移除那个 worker 提交点。当前 [`publish_from_vllm`](../src/mm_infer/vllm_bridge/commit_hook.py)只保留原始采样诊断，**不是规范提交来源**。看补丁时必须读到最终应用结果，不能把两处提交当成同时生效。

辅助侧收到规范 token 后，把它加入对应请求的前缀。例如 [`advance_with_external_tokens`](../src/mm_infer/domain/dual_vllm_runner.py)会推进辅助上下文。它表达的是“下一轮按 Main 选出的 token 继续”，并不等于此刻手工修改 vLLM 的 KV cache。若请求本轮终止，就按终态语义结束请求。

用两轮检查这件事：

```text
第 1 轮：三路输入 P       → Main 最终提交 t1
第 2 轮：三路输入 P + t1  → Main 最终提交 t2
```

如果辅助侧改用自己的 top-1，第二轮的 Base、Domain 和 Main 就不再对同一前缀评分，即使第一轮融合公式本身算对了，连续生成仍然错误。

## 第五步：让请求能够正常结束或中止

连续生成需要明确会话的起点和终点。[补丁 `0003`](../patches/vllm/0003-engine-phase1-lifecycle-dispatch-hooks.patch)除请求创建外，还在 `EngineCore` 的 finish 和 abort 路径增加 hook。项目的 [`lifecycle_hook.py`](../src/mm_infer/vllm_bridge/lifecycle_hook.py)把这些事件交给 [`MainRequestLifecycleManager`](../src/mm_infer/main/lifecycle.py)，释放对应辅助会话。一次请求的基本次序应为：

```text
open(P) → dispatch(step 1) → fuse → canonical commit(t1)
        → dispatch(step 2, P+t1) → fuse → canonical commit(t2)
        → finish 或 abort
```

真实异步执行还必须区分不同请求、不同步骤与 dispatch。超时、取消或错误时应终止该请求的待处理结果，避免迟到分数在另一个轮次被消费。前缀缓存开启时，`vllm/v1/core/sched/output.py` 原本没有向这个桥接层传出足够的本地/外部缓存命中数；[补丁 `0002`](../patches/vllm/0002-scheduler-prefix-cache-metadata.patch)给 `NewRequestData` 增加对应字段，供项目侧核对 Main 与辅助进度。初学时可先用短前缀、关闭缓存完成两轮闭环，再阅读这处正确性补丁。

## 把练习映射回项目的稀疏融合

上面的全词表数组让“同时算分、等待、融合、选词、提交”容易看清。项目的同 Tokenizer 路径实际传的是有限候选的 `SparseDiff`，不是每轮传三整行 logits。阅读顺序是：[`DualVllmTrigger.run_forward`](../src/mm_infer/domain/dual_vllm_runner.py)取得 Base/Domain 候选分数并对共同候选重新评分，随后 [`tfs_sparse_diff.py`](../src/mm_infer/domain/tfs_sparse_diff.py)构造差分，最后 [`fusion_hook.py`](../src/mm_infer/vllm_bridge/fusion_hook.py)把它用于 Main 当前步。

对有效候选 `t`，项目计算的核心量是 `log P_Domain(t) - log P_Base(t)`；当前 `tfs_corrected_delta` 还加入候选概率质量校正 `log(Base 候选质量 / Domain 候选质量)`，并可因检查条件返回空差分。**未进入差分的 Main token 保持原分数**。候选若缺一侧真实分数，不能把未观测的 `logprob` 当成零；真实 runner 会检查重评分请求是否完整返回。候选来自两侧的初始集合，并不意味着最终只保留原始 top-k 的交集：共同候选可以经重新评分获得两侧分数。

这一节与全词表练习是两种不同的分数处理边界，不应把全词表 logits 差直接写成当前稀疏路径的公式。进一步的 TFS 细节、跨 Tokenizer 和提速实验分别见[机制说明](02-how-it-works.md)与[演进时间轴](01-history.md)。

## 第六步：将辅助评分变成独立服务

前五步只解释了引擎内部闭环。要让 Main 引擎调用另一组设备上的 Base 和 Domain，还需要跨进程的数据通道。项目把辅助模型放在 Domain Service 中，用 [gRPC 协议](../proto/domain_data_plane.proto)传递请求打开、逐步推进、稀疏差分和中止事件；Main 侧的 [`session.py`](../src/mm_infer/main/session.py)通过 [`gRPC client`](../src/mm_infer/grpc/client.py)调用服务端。服务端的入口位于 [`src/mm_infer/grpc/`](../src/mm_infer/grpc/)。协议文件现在已经演进到后续阶段，阅读时先只跟踪请求、步骤、差分、提交和中止这些基础语义。

```text
客户端 → Gateway → Main vLLM ── 请求/步骤/提交 ──→ Domain Service
                          ←── 当前步 SparseDiff ── Base + Domain
```

辅助服务必须为每个请求保存自己的前缀状态；Main 只提交调度器最终确认的 token，Domain Service 才能按相同前缀推进。网络错误、超时和客户端取消也要传到该请求的中止路径。这里主要新增**项目代码和进程间协议**，无须再给上游 vLLM 添一套 HTTP API；vLLM 侧仍使用前述生命周期、调度和采样钩子。

## 第七步：让三路计算真正重叠，并隔离并发请求

把 `dispatch` 放在 Main 前向之前只是创造了重叠的时间窗。若 Domain Service 内依次调用 Base、Domain，关键路径仍是 `Base → Domain`；若 Main 在 dispatch 后立即阻塞，关键路径又变成 `辅助计算 → Main`。实际并行实现需要两个独立的辅助执行任务，以及 Main 的异步执行：

```text
同一请求、同一步：
  Base forward ───────┐
  Domain forward ─────┼─ 候选 gather / SparseDiff ─┐
  Main forward ───────┘                            ├─ 采样前融合 → sample
                                                   └─ 等待点只在融合边界
```

因此，前文 [`DualVllmTrigger.run_forward`](../src/mm_infer/domain/dual_vllm_runner.py)的顺序调用只能用于理解基础评分；实际并行方案和性能证据见[项目演进](01-history.md)。其关键还包括保留一次前向的候选分数以免重复前向、在 Main GPU 上做稀疏融合，以及按实际资源安排模型。MIG 在当时的配置中用于隔离 Base、Domain 的资源争用；它是部署选择，不是三路协同的语义前提。

并行后，返回顺序不再等于请求顺序。Main 侧必须按 `(request_id, step_id, dispatch_id)` 找回**本次调度**的结果，再映射到当前 batch 的 logits 行；辅助模型驻留的分数也要按 generation 一次性领取。这样，请求 A 的迟到分数不会落到请求 B，步骤 N 的结果不会落到 N+1。前缀缓存和分块 prefill 还要对齐三路已处理 token 的进度：非生成块负责推进状态，真正采样的块才消费 SparseDiff。这些约束由项目的 [`dispatch_hook.py`](../src/mm_infer/vllm_bridge/dispatch_hook.py)及[前缀缓存元数据补丁 `0002`](../patches/vllm/0002-scheduler-prefix-cache-metadata.patch)承接；独立辅助执行与驻留分数版本化属于项目的提速实现，不能只看 `core.py` 的一个 hook 就认为已经完成。

## 第八步：通过 Gateway 提供可调用的 API

引擎能生成 token 还不等于客户端能调用。项目的 [`gateway.py`](../src/mm_infer/api/gateway.py)定义 `/v1/completions` 和 `/v1/chat/completions` 等入口；[`proxy.py`](../src/mm_infer/api/proxy.py)依据 ControlPlane 的模型注册快照解析别名、校验可路由状态，添加内部路由信息，再将请求转交 Main vLLM。入口还要给请求分配或传递 `X-Request-Id`，使 HTTP 请求、Main 会话、Domain 会话与日志能对应起来。相关注册与路由代码在 [`src/mm_infer/control_plane/`](../src/mm_infer/control_plane/)；这些都是**项目服务层代码**，不属于上游 vLLM 的采样补丁。

一次普通聊天请求可按下面的外部形态理解，`fusion-model` 只是示意别名，实际值以部署配置和 `/v1/models` 为准：

```bash
curl -sS http://127.0.0.1:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Id: tutorial-001' \
  -d '{"model":"fusion-model","messages":[{"role":"user","content":"你好"}],"max_tokens":16}'
```

`stream: true` 时，Gateway 要及时逐块转发 Main 的 SSE 输出，并在取消、断连、超时时清理对应会话。JSON 返回、流式输出、`/v1/models`、健康状态、不可用模型的错误和并发容量限制，都属于服务接口的可用性要求。示例端口 `8100` 是早期本地 Gateway 配置；是否能被其他网络访问，取决于监听地址、代理和网络规则，API 路由本身不保证公网可达。现有代码另有后续阶段接口，本节只取基础服务链路。

## 终点：按服务而非单请求验收

| 里程碑 | 最少要证明什么 |
| --- | --- |
| 引擎闭环 | 同一前缀评分；Main 采样前融合；最终 token 回传；多轮生成正确 |
| 并行链路 | Base、Domain、Main 的执行区间重叠，融合前等待正确结果；测到的延迟与串行基线可比较 |
| 并发隔离 | 两个交错请求的分数、batch 行、前缀和终态互不串用；超时、取消、缓存命中及分块 prefill 正确 |
| 对外 API | 注册后模型可通过 Gateway JSON/SSE 调用；请求 ID 贯通；路由失败和断连能清理会话 |

早期同模型组合的固定基准在同时改变辅助前向次数、GPU 融合、异步调度、模型放置及缓存等条件后，从 `5.2156` 提升到 `26.9343 token/s`；这是**整条优化链路**的结果，不能只记在“把三路启动为并行”这一项上。具体测试合同和分项结果见[项目演进](01-history.md)。

## 最后核对八个问题

1. 三路前向是否基于完全相同的已提交 token 前缀？
2. Base、Domain 任务是否在 Main 前向前启动，且 Main 只在采样点等待？
3. 融合是否落在当前请求的正确 logits 行，并发生在 sampler 之前？
4. 辅助模型下一轮使用的是调度器最终提交的 Main token，还是各自采样的 token？
5. 结束、取消、超时与缓存命中时，旧分数和辅助状态是否会被误用于下一轮？
6. Base 与 Domain 是否真的并发执行，Main 是否只在融合点等待？
7. 两个请求交错和 batch 重排后，分数与会话是否仍能按版本对应？
8. Gateway 的 JSON/SSE 请求、路由失败与客户端断连能否走完整生命周期？

能用源码解释并验证这八点，才从引擎内的一次生成走到了可调用的同 Tokenizer 协同推理服务。之后再研究跨 Tokenizer 和其他模型引擎，会更容易看出每项改动解决的是哪一段问题。
