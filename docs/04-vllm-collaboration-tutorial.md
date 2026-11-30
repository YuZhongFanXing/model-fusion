# 从原生 vLLM 到三模型协同推理服务

[返回 README](../README.md) · [项目总览](00-overview.md) · [融合机制](02-how-it-works.md)

这篇教程沿着**请求进入 → 每步评分与采样 → 状态推进 → 并行与多请求 → API 返回**的顺序，解释如何在原生 vLLM 上接入同 Tokenizer 的三模型协同推理。每一步先说原生代码做什么，再说本项目为何要改、改在哪里、如何验证。Main 负责最终选词；Base 和 Domain 对同一已提交前缀评分，为 Main 提供差分。

基准是固定的上游 vLLM commit [`92879e12b`](https://github.com/vllm-project/vllm/tree/92879e12ba130e12bcc2728939eba86b2644122f)。本仓库保存[有序补丁](../patches/vllm/README.md)及项目代码。短代码展示关键调用顺序，省略了无关参数；以补丁最终应用结果为准。教程沿同 Tokenizer 的早期服务架构讲解：当时 Domain 是独立 gRPC 服务；当前 DSX 基线已改为进程内协调，不能用第 8 节的早期部署图描述当前服务。跨 Tokenizer 和投机路径也不在本教程范围内。

## 0. 原生 vLLM 怎样生成一个 token

下表的链接指向**尚未打本项目补丁的上游代码**。“先找什么”是阅读入口，不是修改清单。

| 原生文件 | 先找什么 | 原本的作用 |
| --- | --- | --- |
| [`engine/core.py`](https://github.com/vllm-project/vllm/blob/92879e12ba130e12bcc2728939eba86b2644122f/vllm/v1/engine/core.py) | `add_request`、`step`、`scheduler.update_from_output` | 接收请求、组织一轮执行、确认输出与终态 |
| [`core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/92879e12ba130e12bcc2728939eba86b2644122f/vllm/v1/core/sched/scheduler.py) | `schedule` | 决定本轮处理哪些请求和多少 token |
| [`worker/gpu_model_runner.py`](https://github.com/vllm-project/vllm/blob/92879e12ba130e12bcc2728939eba86b2644122f/vllm/v1/worker/gpu_model_runner.py) | `compute_logits`、`_sample` | 得到当前步 logits，调用采样器 |
| [`sample/sampler.py`](https://github.com/vllm-project/vllm/blob/92879e12ba130e12bcc2728939eba86b2644122f/vllm/v1/sample/sampler.py) | `Sampler` | 根据分数和采样参数选 token |

```text
EngineCore 接收请求 → Scheduler 安排本轮 → GPUModelRunner 前向得 logits
                   → Sampler 选词 → Scheduler 确认实际新增 token
```

这里有两个不同时间点：**采样前**可以修改 Main logits；**调度器确认输出后**才能把实际新增 token 告诉辅助模型。把这两个位置混在一起，容易造成三路前缀错位。

## 1. 请求进入：建立三路相同的前缀

**原生行为。**`EngineCore.add_request` 把客户端请求变成 vLLM 的 `Request`；它不知道还有两个模型要跟随这个请求。

**项目要解决什么。**记录 `request_id`、prompt token IDs 和 tokenizer 标识，打开辅助会话。三路模型的第一个生成步必须看到相同的 token ID 前缀 `P`，仅比较解码文本不够。

**修改原生代码。**[补丁 `0003`](../patches/vllm/0003-engine-phase1-lifecycle-dispatch-hooks.patch)在 `vllm/v1/engine/core.py` 创建 Request 后插入：

```python
req = Request.from_engine_core_request(request, self.request_block_hasher)
maybe_open_phase1_request_session(request=request, vllm_config=self.vllm_config)  # 新增
```

补丁还新增 `vllm/v1/engine/mm_infer_phase1_hook.py` 作为**vLLM 内的桥接文件**，由它调用项目的 [`lifecycle_hook.py`](../src/mm_infer/vllm_bridge/lifecycle_hook.py)与 [`main/lifecycle.py`](../src/mm_infer/main/lifecycle.py)。原生 vLLM 继续管理 Main 请求，辅助会话状态由项目管理。

**验证。**记录三个模型收到的 prompt token ID 列表，逐项核对相同，并确认这个请求只打开一组关联会话。

## 2. 调度一轮：在 Main 前向前派发辅助评分

**原生行为。**`core.py` 的 `scheduler.schedule()` 产出本轮 `scheduler_output`，随后 `model_executor.execute_model()` 启动 Main 前向。原生流程没有 Base、Domain 的评分任务。

**项目要解决什么。**利用本轮调度信息提前发出辅助评分，让三路都针对**当前已提交前缀**计算。若在这里等待差分，Main 仍会排在辅助计算后面。

**修改原生代码。**[补丁 `0003`](../patches/vllm/0003-engine-phase1-lifecycle-dispatch-hooks.patch)在 `vllm/v1/engine/core.py` 的普通执行和批队列执行路径都加入 dispatch：

```python
scheduler_output = self.scheduler.schedule()
maybe_register_phase1_step_dispatch(scheduler_output=scheduler_output)  # 新增
future = self.model_executor.execute_model(scheduler_output, non_block=True)
```

新建的 engine hook 调用项目的 [`dispatch_hook.register_from_vllm`](../src/mm_infer/vllm_bridge/dispatch_hook.py)。结果至少按 `request_id`、`step_id` 和 `dispatch_id` 绑定：分别区分请求、生成步骤和该步的一次派发，避免“最新结果”被另一轮拿走。

**验证。**同一步 trace 中 dispatch 早于 Main forward；此处只是发起任务，真正的重叠要到第 6 节验证。

## 3. 采样前：修改 Main 当前请求的 logits

**原生行为。**`GPUModelRunner` 前向得到 logits，然后应用结构化输出约束，再调用 `_sample()`。这个位置既有当前 batch 的请求顺序，也还来得及影响选词。

**项目要解决什么。**取得 Base、Domain 对本步的差分，找到当前请求对应的 logits 行，仅修正有效候选，再交回 Main 原有采样器。如果辅助结果尚未到达，Main 只在这里等待本步结果。

**修改原生代码。**[补丁 `0004`](../patches/vllm/0004-worker-phase1-fusion-commit-hooks.patch)在 `vllm/v1/worker/gpu_model_runner.py` 的 logits 与 grammar mask、`_sample()` 之间插入：

```python
logits = maybe_apply_phase1_pre_sampling_fusion(
    scheduler_output=scheduler_output,
    input_batch=self.input_batch,
    logits=logits,
)
# 原有 grammar mask 和 _sample(logits, ...) 随后执行
```

补丁新增 `vllm/v1/worker/mm_infer_phase1_hook.py` 作为桥接，实际查找差分和融合由项目的 [`fusion_hook.py`](../src/mm_infer/vllm_bridge/fusion_hook.py)完成。补丁还给辅助模型的 worker 增加 logits 捕获入口；项目的 [`logits_capture_hook.py`](../src/mm_infer/vllm_bridge/logits_capture_hook.py)默认只截取 top-k，**不是完整词表接口**。高层 `LLM.generate(logprobs=k)` 返回的也是有限候选的 logprob，不能当成全词表 logits。

先用完整词表的小例子看插入位置；它是教学例子，并非项目的稀疏公式：

| token | A | B | C |
| --- | ---: | ---: | ---: |
| Main logits | 2.0 | 1.5 | 0.2 |
| Base logits | 1.0 | 2.0 | 0.0 |
| Domain logits | 0.5 | 3.0 | 0.0 |
| Main + Domain − Base | 1.5 | 2.5 | 0.2 |

贪心时 Main 原本选 A，融合后选 B。全词表下，`Domain logits − Base logits` 和 `log P_Domain − log P_Base` 只相差对**所有** token 相同的常数，贪心结果相同。稀疏融合只改部分 token，不能照搬这条等价关系。项目实际传 `SparseDiff`：[`dual_vllm_runner.py`](../src/mm_infer/domain/dual_vllm_runner.py)取得候选的两侧真实分数，[`tfs_sparse_diff.py`](../src/mm_infer/domain/tfs_sparse_diff.py)计算 `log P_Domain(t) − log P_Base(t)`，并可加入候选质量校正。未覆盖的 Main token 保持原分数；缺失的辅助分数不能填零。

**验证。**用可控差分让 A、B 的赢家交换；再把两个请求放进同一 batch，确认每份差分只改对应的 Main logits 行。

## 4. 采样后：提交 Main 最终确认的 token

**原生行为。**`_sample()` 给出采样结果后，`scheduler.update_from_output()` 还会处理 EOS、stop 和长度限制，产出 `EngineCoreOutput.new_token_ids`，这才是本轮实际新增的 token。

**项目要解决什么。**Base、Domain 下一轮必须跟随 Main 最终提交的 token。若使用它们自己的 top-1，第二轮起三路前缀就不同；若过早使用采样结果，终止边界可能错位。

**修改原生代码。**最终生效的[补丁 `0008`](../patches/vllm/0008-engine-final-canonical-commit-hook.patch)在 `vllm/v1/engine/core.py` 的调度器更新之后提交：

```python
engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)
for outputs in engine_core_outputs.values():
    maybe_publish_phase1_canonical_commits(  # 新增
        scheduler_output=scheduler_output, engine_core_outputs=outputs
    )
    maybe_finish_phase1_request_sessions(engine_core_outputs=outputs)
```

engine hook 进入项目的 [`commit_hook.publish_final_from_vllm`](../src/mm_infer/vllm_bridge/commit_hook.py)，辅助侧再推进自己的前缀。`0008` 同时移除了 `0004` 较早在 `GPUModelRunner` 采样后发布 token 的调用；**worker 采样点不是最终规范提交来源**。批队列模式下，`0008` 还要求先处理依赖前一次提交的队列结果，防止下一步等待尚未发布的 token。

**验证。**连续两轮：第 1 轮三路输入 `P`，Main 提交 `t1`；第 2 轮三路输入都必须是 `P + t1`。测试 EOS/stop 时辅助侧不应多推进一个 token。

## 5. 请求结束：finish、abort 和缓存进度

**原生行为。**vLLM 会结束或中止自己的请求；prefix cache 命中时可能跳过部分 prompt 计算。原有调度输出没有向桥接层传出足够的缓存命中量。

**项目要解决什么。**释放辅助会话，并在缓存命中或分块 prefill 时对齐三路已处理的前缀。否则 Main 已进入生成，辅助侧却可能还认为本轮只是 prefill。

**修改原生代码。**[补丁 `0003`](../patches/vllm/0003-engine-phase1-lifecycle-dispatch-hooks.patch)在 `core.py` 的 finish、abort 路径加 hook，项目的 [`lifecycle_hook.py`](../src/mm_infer/vllm_bridge/lifecycle_hook.py)关闭对应会话。[补丁 `0002`](../patches/vllm/0002-scheduler-prefix-cache-metadata.patch)修改原生 `vllm/v1/core/sched/output.py` 的 `NewRequestData`，新增 `num_local_cached_tokens` 和 `num_external_cached_tokens`。这是**调度元数据修改，不只是 hook**。[补丁 `0006`](../patches/vllm/0006-engine-request-error-isolation.patch)进一步把协同路径错误归属到对应请求。

**验证。**正常完成、客户端取消、辅助超时后，会话和待处理结果都清理；缓存命中及分块 prefill 后，三路对齐相同前缀才进入生成步融合。

至此跑通**单请求连续生成**，但还没有证明三路真正同时执行，也没有证明交错请求不会串状态。

## 6. 从提前派发走到真正并行

**原生行为。**`core.py` 可以非阻塞启动 Main；原生 vLLM 不会替项目安排 Base、Domain。第 2 节的 dispatch hook 只创造重叠窗口。

**项目要解决什么。**让 Main forward 与辅助评分重叠，Base 和 Domain 两路 forward 也重叠；Main 只在第 3 节的融合点等待本步差分。

```text
调度完成 ─┬─ Main forward ────────────┐
          ├─ Base forward ──┐        ├─ 融合 → Main sampler
          └─ Domain forward ┴─ 差分 ─┘
```

**修改在哪里。**原生 vLLM 仍沿用 `core.py` 的 dispatch 插入点和 `gpu_model_runner.py` 的融合插入点。异步任务提交、等待及结果绑定由项目的 [`dispatch_hook.py`](../src/mm_infer/vllm_bridge/dispatch_hook.py)和 [`async_diff.py`](../src/mm_infer/main/async_diff.py)处理。辅助执行路径也必须分别调度两路模型：当前仓库基础 [`DualVllmTrigger.run_forward`](../src/mm_infer/domain/dual_vllm_runner.py)先 Base 后 Domain，**不能据此宣称三路前向已经并行**。早期提速实现另以并行辅助 worker、驻留候选分数及 Main GPU 稀疏融合缩短关键路径；MIG 是当时隔离两路资源争用的部署选择，不是协同语义的前提。见[演进时间轴](01-history.md)。

**验证。**同一请求、同一步 trace 中，三路 forward 时间区间重叠，融合发生在辅助结果到齐之后。固定模型、设备、缓存、prompt 和输出长度，再比较端到端性能；组合优化的收益不能全归给 dispatch hook。

## 7. 多请求交错：分数和前缀不能串用

**原生行为。**vLLM 会把多个请求放入同一 batch，行顺序可能变化；异步辅助结果也未必按派发顺序返回。

**项目要解决什么。**A 请求的差分只能修改 A 的 Main logits 行；步骤 N 的迟到结果不能被 N+1 消费。辅助模型驻留的 logits 也不能只存放在一个可被下一次 forward 覆盖的“最新值”槽。

**修改在哪里。**原生 `gpu_model_runner.py` 的[补丁 `0004`](../patches/vllm/0004-worker-phase1-fusion-commit-hooks.patch)提供 batch 请求行绑定入口；项目的 [`dispatch_hook.py`](../src/mm_infer/vllm_bridge/dispatch_hook.py)及 [`fusion_hook.py`](../src/mm_infer/vllm_bridge/fusion_hook.py)按 `(request_id, step_id, dispatch_id)` 关联差分与当前行。驻留分数还需要 generation 标识及一次性消费。原生 `core/sched/output.py` 的[补丁 `0002`](../patches/vllm/0002-scheduler-prefix-cache-metadata.patch)透出缓存命中量，供项目核对进度。同一请求的分块 prefill 要依序推进；非生成块不能被误当成等待差分的生成步。

**验证。**交错发送两个不同 prompt，覆盖同批执行、分别取消其中一个、缓存命中和长 prompt 分块；检查每个请求的差分、提交、终态与 trace 身份一致。单请求测试发现不了这类串用。

## 8. 从引擎到对外服务：Domain Service 和 Gateway

**原生行为。**vLLM Main 引擎能生成文本，但不知道项目的辅助模型注册、跨进程差分和融合模型别名。

**项目要解决什么。**Base、Domain 作为 Domain Service 独立运行；客户端通过一个可路由、可取消、可流式读取的接口请求融合模型。

**修改在哪里。**主要增加**项目服务代码，不再修改原生 vLLM 采样器**。早期同 Tokenizer 服务里，Main 的 [`session.py`](../src/mm_infer/main/session.py)通过 [`gRPC client`](../src/mm_infer/grpc/client.py)与 Domain Service 通信；[协议](../proto/domain_data_plane.proto)承载打开请求、推进步骤、差分和中止。协议现在包含后续阶段字段，这里只读基础生命周期。项目的 [`gateway.py`](../src/mm_infer/api/gateway.py)提供 `/v1/completions`、`/v1/chat/completions` 等入口；[`proxy.py`](../src/mm_infer/api/proxy.py)依据 ControlPlane 注册快照解析模型别名和路由，再转发给 Main。`X-Request-Id` 贯通 HTTP、Main、Domain 与日志；[`api/lifecycle.py`](../src/mm_infer/api/lifecycle.py)管理并发容量、断连、超时和取消。当前 DSX 部署的实际拓扑见[当前系统](03-current-system.md)。

```text
客户端 → Gateway → Main vLLM ── open / step / commit / abort ──→ Domain Service
                     ↑                  ← SparseDiff ───────── Base + Domain
                     └─ JSON 或 SSE 返回
```

早期本地 Gateway 示例端口为 `8100`；`fusion-model` 是占位别名，实际别名先查部署的 `/v1/models`：

```bash
curl -sS http://127.0.0.1:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Id: tutorial-001' \
  -d '{"model":"fusion-model","messages":[{"role":"user","content":"你好"}],"max_tokens":16}'
```

**验证。**分别请求 JSON 与 `stream: true` 的 SSE，检查连续 token、逐块转发、不可用模型报错、断连和取消时的清理。API 路由是否能被其他网络访问，还取决于监听地址、代理和网络规则。

## 回看：原生文件、桥接 hook、项目代码分别做了什么

| 能力 | 直接修改的原生 vLLM 文件 | 补丁后的动作 | 项目侧接手 |
| --- | --- | --- | --- |
| 请求与步骤进入辅助链路 | `vllm/v1/engine/core.py` | 打开会话、调度后 dispatch、finish/abort（`0003`） | 生命周期和辅助调度 |
| 采样前融合 | `vllm/v1/worker/gpu_model_runner.py` | 捕获 logits、绑定 batch 行、融合后交给 sampler（`0004`） | 候选差分和 Main 融合 |
| 最终 token 提交 | `vllm/v1/engine/core.py` | 调度器确认输出后提交（`0008`） | 辅助前缀推进 |
| 缓存和错误 | `vllm/v1/core/sched/output.py`、`engine/core.py` | 透出 cache 元数据（`0002`），按请求处理失败（`0006`） | 三路进度和终态 |
| 并行、Domain Service、Gateway | 沿用上述插入点 | 不额外修改原生采样器 | 异步执行、跨进程通信、路由和 HTTP/SSE |

这些改动以补丁交付。`mm_infer_phase1_hook.py` 是**新增在 vLLM 树内的桥接文件**；`src/mm_infer/` 是**项目实现**。不要把“新增 hook”与“修改原生文件”看作同一件事，也不要把后续 Phase 2/3 的 sampler、scheduler 补丁算进这条基础路径。

服务级终点是：一个请求多步生成正确；三路计算真实重叠；两个请求交错仍不串状态；完成、取消、缓存命中均保持前缀一致；客户端获得正确 JSON/SSE。早期固定基准记录整条优化链路从 `5.2156` 到 `26.9343 token/s`，它同时改变前向次数、异步调度、GPU 融合、设备放置和缓存，不能归因于单个 hook。测试合同见[演进时间轴](01-history.md)。
