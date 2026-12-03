# DSX + llama.cpp 协同推理加速：沿一次请求读代码

[返回 README](../README.md) · [当前架构](project-technical-document.md) · [验证基线](implementation-summary.md) · [早期 vLLM 教程](04-vllm-collaboration-tutorial.md)

本文以仓库固定的 DSX 分支快照 `e4ec148c22267d5acad71ddef2b400f16a7d89e7` 为准，解释**当前异构引擎路径**怎样减少每步等待与重复计算。Main 是 DSX DeepSeek，Base 和 Domain 是两个 llama.cpp Qwen3.5 worker；vLLM 管理请求调度，项目的 native backend 协调实际计算。这里的目标是读懂加速设计、源码位置和验证边界，不要求先研究跨 Tokenizer 的概率映射或候选树数学推导。

先记住一条因果约束：第 `n+1` 步必须等第 `n` 步选出的 token 提交后才能开始；能重叠的是**同一步内**的 Main 前缀准备与两路辅助评分，不能凭空并行生成未来 token。

## 1. 先画出当前请求的关键路径

```text
Gateway 接收请求 → vLLM EngineCore 调度 → native backend 打开三路状态
                                          ├─ DSX prepare_prefix ──────────┐
                                          ├─ llama.cpp Base tree scoring ──┤
                                          └─ llama.cpp Domain tree scoring ─┤
              等三路结果 → DSX gather 候选 → 稀疏融合/选词 → canonical commit
              下一步用已提交前缀；最后经 Gateway 返回 JSON/SSE
```

入口见 [`LlamaCppExecutor`](../src/mm_infer/llama_cpp/executor.py)、[`scheduler_bridge.py`](../src/mm_infer/llama_cpp/scheduler_bridge.py)和 [`native_backend.py`](../src/mm_infer/llama_cpp/native_backend.py)。Base、Domain 的物理执行在 [`native_worker.cpp`](../src/mm_infer/llama_cpp/native_worker.cpp)，DSX 的进程通信封装在 [`dsx_worker.py`](../src/mm_infer/llama_cpp/dsx_worker.py)。当前数据面在 Main 进程内协调 worker，不经过早期独立 Domain gRPC 服务；[架构文档](project-technical-document.md)列出了进程边界。

判断一项优化是否值得做，可以把一轮的耗时粗略拆成：

```text
等待时间 ≈ max(DSX 前缀准备, Base/Domain 辅助评分)
         + 候选读取与融合 + 提交/通信开销
```

这是**并行成立时的示意**，不是从日志直接测得的公式。若三路实际串行，主要计算时间就会相加；若 GPU1 资源争用严重，即使任务同时发出，辅助计算也可能变慢。

## 2. Base 与 Domain：两路任务并行评分

**原有缺口。**每个 token 都要得到 Base、Domain 对相同辅助前缀和候选分支的分数。如果先等 Base 完成再运行 Domain，两次前向落在同一轮的串行关键路径上。

**代码怎么做。**[`NativeLlamaTreeRounds.round_topks`](../src/mm_infer/llama_cpp/native_rounds.py)用常驻的双线程池分别向 Base、Domain 的独立 worker 进程派发 `score_tree`，然后收取两份结果。常驻池避免每轮重建、回收 Python 工作线程；任务提交并行不等于 GPU 核函数必然完全重叠，当前两路还共用 GPU1。

```python
# native_rounds.py：简化后的关键顺序
domain_future = pool.submit(score_tree, domain_worker)
base_future = pool.submit(score_tree, base_worker)
domain_result = domain_future.result()
base_result = base_future.result()
```

**为什么还要做状态检查。**两个模型只负责独立评分，不能各自推进成不同的最终答案。调用前会核对分支路径一致，提交时以 Main 的规范选择推进；某个 worker 的部分提交失败会封锁该请求后续评分。若同卡并行导致资源问题，代码保留显式串行诊断开关，但默认路径仍同时提交两路。

**怎么验证。**比较同一轮 `base_seconds`、`domain_seconds` 与 `tree_wall_seconds`，再结合 worker 时间线判断是否真的重叠；只看线程池代码不能推断加速倍数。[对应单元测试](../tests/unit/test_llama_cpp_native_rounds.py)检查双路调用与失败路径。

## 3. DSX Main：把前缀准备放到辅助评分等待窗口里

**原有缺口。**若等 Base/Domain 评分结束才让 DSX 处理同一请求的前缀，Main prefill 与辅助评分就串行相加；长 prompt 的首 token 会尤其慢。

**代码怎么做。**[`NativeLifecycle.open_request`](../src/mm_infer/llama_cpp/native_backend.py)在请求准入、已有 prompt token IDs 时发起 `prefetch_main_prefix`。backend 用一个持久 `ThreadPoolExecutor` 提交 DSX 的 `prepare_prefix`；到融合前 `consume_main_prefetch` 等待它完成。[`DsxMainWorker.prepare_prefix`](../src/mm_infer/llama_cpp/dsx_worker.py)让 DSX 保留此请求的前缀状态，后续 `candidate_scores` 在同一前缀上读取候选分数，不再为同一候选评分额外做一次完整前向。

```text
请求准入：DSX prepare_prefix ──────────────┐
同一请求：Base/Domain 候选树评分 ──────────┤
融合之前：join DSX future → candidate_scores
```

**正确性条件。**预取只准备**物理前缀**，不替 Main 提交 token。`candidate_scores` 比较请求 ID 与完整 token 前缀；不匹配时走保守 reset/replay，而不是复用别的请求或旧轮的 KV。取消请求时必须先处理在途 prefetch，避免迟到任务重新触碰已清理状态。[backend 测试](../tests/unit/test_llama_cpp_native_backend.py)覆盖了预取消耗及取消清理。

**怎么验证。**记录同一 attempt 的 `main.prepare_prefix` 与 `base.tree`、`domain.tree` 起止时间，检查区间是否重叠。当前 8 条 Harness 工具请求中，7 条的首次 DSX 前缀处理时间长于两路辅助首次评分；因此这些请求的首段延迟主要不能靠再缩短辅助评分来解决。该观察来自[验证报告](implementation-summary.md)，不是所有请求的普遍结论。

## 4. Main 只读所需候选；必要时从同一驻留状态回退

**原有缺口。**Base/Domain 最终只修正少量 Main 候选。若每步都让 DSX 把完整词表传出，通信与 CPU 处理会随词表大小增长；若只拿稀疏候选，又可能在 Main 原最高分被负差分压低后，漏掉候选集外的真正赢家。

**代码怎么做。**[`DsxMainWorker.candidate_scores`](../src/mm_infer/llama_cpp/dsx_worker.py)向 DSX worker 传候选 ID，worker 在驻留前缀上返回这些候选的 logits 和 Main 原始最高分。项目的 [`choose_sparse_token`](../src/mm_infer/llama_cpp/dsx_worker.py)对候选加稀疏差分；若有限分数不足以确定赢家，就抛出 `SparseSelectionNeedsFullScores`。[`native_backend.py`](../src/mm_infer/llama_cpp/native_backend.py)接着调用 `resident_logits`，从**同一请求、同一前缀、同一次前向留下的状态**读取全词表分数，完成精确选词。

```text
常见路径：DSX 驻留分数 → 仅 gather 候选 → 融合选词
不确定路径：同一驻留分数 → 全词表读取 → 融合后确认赢家
```

这不是“永远不传全词表”。当前 DSX 全词表回退的一帧约 `517120` 字节。关键是**只在确有必要时读取**，且回退不重复前向。[DSX 补丁 `0002`](../patches/dsx/0002-resident-binary-logits.patch)让物理 worker 校验请求 ID 和完整前缀，并用二进制 float32 帧返回驻留分数；Python 侧也再次检查形状和有限值。[稀疏选词测试](../tests/unit/test_dsx_worker_sparse.py)覆盖同前缀复用与错误请求拒绝。

**怎么验证。**构造 Main 原最高分被负差分降低、集外候选可能获胜的例子；稀疏路径应触发回退，最终赢家应与完整词表融合一致，同时 DSX 的 prepare/forward 次数不应因回退增加。

## 5. llama.cpp worker：复用分支状态并控制传输

**原有缺口。**辅助候选树的多个分支若从头重复处理共享前缀，会增加每轮计算；若把每个分支的分数都包装成大量 JSON 行，跨进程解析也会占用时间。Qwen3.5 的混合状态又使“复制一段 KV 就一定正确”这个假设不安全。

**代码怎么做。**[`native_worker.cpp`](../src/mm_infer/llama_cpp/native_worker.cpp)按请求保存 `State`，按树分支复用已经计算的前缀，并支持 hybrid sequence copy/chunk 路径；树评分以结构化二进制帧返回，Python [`native_worker.py`](../src/mm_infer/llama_cpp/native_worker.py)按帧读取，[`native_rounds.py`](../src/mm_infer/llama_cpp/native_rounds.py)只生成后续协议需要的最终 tuple 视图。当前环境打开 hybrid sequence copy/chunk，Qwen worker 使用 `n_ubatch=1` 以保持分支复制的正确性；这是用更受约束的微批量换取正确分数，不能宣传成无限制的 batch 加速。配置见 [`baseline.env.sh`](../configs/baseline.env.sh) 与[验证报告](implementation-summary.md)。

**怎么验证。**同一分支分别用状态复用和保守重算得到分数，比较候选、logits 与最终 token；再测二进制帧传输和每轮墙钟时间。只通过“进程没崩”不足以证明混合 KV 正确。

## 6. 设备放置、缓存和长上下文：优化有边界

当前部署是两张 A100 80GB：GPU0 主要承载 DSX Main，GPU1 同时放部分 DSX 专家及两个 Qwen worker，部分专家位于 CPU pinned arena。它**不是**早期双 MIG 的 Base/Domain 隔离布局。Main 与辅助模型共享 GPU1 的部分资源，因而“并行发起”可能伴随 GPU 争用。放置与显存现场见[验证报告](implementation-summary.md)。

当前同请求 DSX 增量 KV、Main prefetch、llama.cpp hybrid sequence copy/chunk 和 CUDA Graph 开启；DSX **跨请求** KV 复用关闭，vLLM 的物理 prefix cache 也未管理这条 native 路径。长对话每轮重复带入工具定义和历史时，首 token 仍可能受长 prefill 支配。当前 8 条带 36 个工具定义的 Harness 请求，首段正文耗时中位数为 `30.29 s`；这个数不能用短 prompt 的 decode tokens/s 解释。

## 7. 怎样做可信的提速实验

先固定模型权重、prompt、输出长度、采样参数、缓存、设备放置、并发和 Gateway 日志开关，再分别测 **首段延迟、端到端输出速度、Main prefill、Base/Domain 评分、候选读取、IPC、GPU 占用**。每条请求用同一 ID 串起 Gateway、调度和 worker 事件；并发时不能把进程累计计数的差值直接当作某一请求的耗时。

仓库有三组容易混淆的数字：

| 记录 | 条件与可用结论 |
| --- | --- |
| `3.744 → 13.729 tokens/s` | 报告称同一中文短窗基准修复前后结果；改动包含多项，不能归功于某一个优化，也不能据此推断任意负载的提升 |
| `13.729 tokens/s`、平均首 token `0.699 s` | 固定中文 prompt、温度 0、预热 1×64 后串行 10×64，HTTP/SSE 端到端结果 |
| `7.143 tokens/s` | 后续启用运行归档的短窗测量；与 13.729 的不同日期记录缺少同负载开关对照，日志开销尚未单独量化 |

这些数字见[验证报告](implementation-summary.md)。早期 Qwen 同 Tokenizer 栈的 `5.22 → 26.93 token/s` 使用另一套模型、引擎和测试合同，**不能写成 DSX + llama.cpp 的加速成果**。当前双请求验收也不等于已证明并行批量融合吞吐。

读完后，可以用四个问题自检：Base 与 Domain 是否真正同时执行？DSX prefetch 是否只准备物理状态并在融合前正确 join？稀疏赢家不确定时，回退是否读取同一次前向的驻留分数？性能报告是否把短窗 decode 与长 prompt 首段延迟分开？能沿源码和日志回答这些问题，才真正理解这套异构引擎路径的加速边界。
