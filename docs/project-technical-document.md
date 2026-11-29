# 当前架构与代码导航

## 服务与计算路径

系统以一个 Main 和一组 Base/Domain 做逐 token 融合。Base/Domain 使用相同 tokenizer，
Main 与辅助模型使用不同 tokenizer。领域模型不独立输出最终答案。

```mermaid
flowchart TD
    C[客户端或 Agent] --> G[Gateway :18130]
    G --> M[vLLM Main :18132]
    G --> P[ControlPlane :19390]
    M --> E[LlamaCppExecutor / SchedulerBridge]
    E --> D[DSX Main GPU0 + GPU1 + CPU]
    E --> H[请求账本与跨 tokenizer converter]
    H --> B[llama.cpp Base GPU1]
    H --> Q[llama.cpp Domain GPU1]
    B --> F[候选树评分与概率映射]
    Q --> F
    F --> S[Main 候选分数 + 领域稀疏差分]
    D --> S
    S --> K[贪心选择与 canonical commit]
    K --> M
    M --> G
```

Gateway 负责公共请求、路由和 JSON/SSE 转发。ControlPlane 维护模型注册与健康信息。
vLLM EngineCore/Scheduler 管理生成请求，`LlamaCppExecutor` 将模型前向交给外部 worker；
vLLM 的 metadata model 目录不提供实际 Main 权重。

当前 native backend 在 Main 进程中协调 DomainRuntime，调用独立 DSX/llama.cpp worker 进程。
协同保留 protocol v3 的 OpenRequest、AdvanceBatch、commit 和 terminal 语义，但数据面
使用进程内调用/Future，不经过独立 Domain gRPC 服务。配置中的 `19301` 是 Domain 注册信息，
当前 native 部署不会启动该端口的 Domain 服务。

## Tokenizer、候选树与融合

`Phase3ServiceSetup` 装配 tokenizer、converter、committer 和 FM assigner。
converter 将 Main 的规范前缀转换成辅助模型 token 空间，构造候选树；Base/Domain 对同一批
分支独立评分。概率质量转换回 Main token 空间后形成 sparse diff，DSX 只返回所需候选分数。
最终选择由 `choose_sparse_token` 完成，当前验收使用贪心解码。

内部配置通过 `execution/registry.py` 的角色工厂加载 worker，通过 `tokenization/` 的结构检查和
committer 工厂加载 tokenizer。启动先核对 Base/Domain 编码语义和各自 GGUF 的 token ID，
再核对 worker 返回的实际词表长度。详细字段与扩展入口见[配置说明](../configs/README.md)。
Main 原最高分被负差分降低而候选集不足以确定赢家时，从同一驻留前缀 gather 全词表评分，不重复执行前向；不会继续使用未经校正的原最高分。

稀疏选词和全词表回退均使用 `main_logit + fusion_weight * domain_delta`。权重为 0 时，
选用满足请求语法约束的 Main 最高分 token。当前配置为 `tfs_corrected_delta`、`tfs_z=0.99`、`fusion_weight=1.0`。
回退时 DSX 校验最近一次候选评分的请求 ID 和完整前缀，直接通过单行元数据和二进制 float32 帧传出驻留分数。
领域差分是 Domain 相对 Base 的校正，不能把 Base/Domain 独立生成后的文本投票称为该流程。
差分可以为空；`biased_steps` 统计存在非空差分的步骤，不保证每个步骤均改变最终 token。

Main commit 是唯一规范输出来源。committer 推进字节/token 边界及辅助分支状态，未选中的
分支不得污染规范前缀。Main、Base、Domain 各自维护物理状态和缓存，逻辑账本按请求 ID 隔离。
Main 前缀预取与候选树计算可重叠；DSX 前缀不匹配时走保守 reset/replay。
Base/Domain 部分 commit 失败后，该请求的后续评分和提交被禁止，等待上层终止并清理物理状态。

## 调度、资源与上下文

当前配置的公开总窗口为 256000 Main tokens，DSX 物理 ctx=262144，Base/Domain 物理 ctx=16384。
8K、32K、64K、128K、256000 容量梯度已在 GPU 上验证。确定性 PromptView、输出预留及
上下文校验属于推理层；这些容量实验不代表长文检索质量验收。DSX chunk=4096，覆盖 2432-token decoder cone。
辅助逻辑视图预算为 3072 个 Main tokens。每段预留完整的 2048 个输出位置时，视图可容纳 1015 个输入位置，另有 8 个安全余量和 1 个下一 token 预留位置。
转换后的辅助前缀、树路径和 commit 另按实际辅助 token 计数校验物理容量。
当前提供超限拒绝保护，尚未验收跨 tokenizer 膨胀时的自适应确定性收缩。
同步生成路径在窗口耗尽时复用已有 commit/handoff/open 事务；配置窗口不会只影响第一次 PromptView。

当前 native 路径不向 vLLM 暴露可管理的物理 KV group，vLLM prefix cache 关闭。
同请求 DSX 增量 KV、Main prefetch、llama.cpp hybrid sequence copy/chunk 和 CUDA Graph 开启；
跨请求 DSX KV 复用关闭。实际 Main 命令由 native 适配层选择同步调度，不能只根据 YAML 中的
通用调度字段判断最终执行方式。以 `start.sh --dry-run` 的命令为准。

双请求验收使用 `synchronous_sparse`、`max_advance_batch=1`，并未证明并行批量融合吞吐。
GPU0 驻留 DSX Main，GPU1 同时驻留 DSX 辅助专家及两个 Qwen3.5 worker；部分专家位于
CPU pinned arena。具体占用和 CPU 绑核要求见基线及环境文档。

## 生命周期与观测

请求经历 open → dispatch/forward → sparse fusion → canonical commit → finish/abort。
每次提交必须属于当前请求和逻辑位置；状态不一致不能静默退化为错误的融合结果。
原生验收同时检查 Main/Domain session 表、worker 请求表清空和重复请求一致性。

普通 trace 记录 request identity、PromptView、canonical commit 和 lifecycle summary。
当前 native sparse 路径的通用 `fusion_count` 与 `work_accounting` 不完整；判断融合是否实际执行
需要结合 native backend 的 `biased_steps`、worker 统计和提交账本。
可选 converter 可视化使用 `MM_INFER_PHASE3_VISUALIZATION_TRACE_PATH`，会增加采集开销。

## 测试日志与故障回溯设计

### 运行归档与请求查询

完整启动创建 `var/trace/baseline/runs/<run_id>/`，重复启动已有服务复用当前归档。配置摘要和 Git revision 保存在 manifest。Gateway 将公共请求 ID 绑定到独立 attempt，原生引擎从内部路由 UUID 继承该身份。逐进程事件提供阶段耗时，Main trace 保留视图与提交账本。单次查询命令与字段说明见 [OpenCode 使用指南](opencode-usage.md#出现问题时查哪条日志)。

内网测试部署默认开启 `MM_INFER_LOG_NATIVE_CALLS=1`。DSX Main、llama.cpp Base/Domain 在发送原生调用前记录操作名、输入规模、worker PID 和 stderr 文件名，返回时记录耗时。异常记录 Python 错误类型以及当时可取得的子进程退出码。进程突然退出时，已写入的调用起点仍可用于定位。启动前设置此变量为 0 可减少逐调用的磁盘开销。

启动脚本将模型加载前的预检和启动进度写入 `startup.log`。独立的 `host-log` 进程随同一 manifest 启停，每轮采样后等待 5 秒，记录两个 GPU 的 PCI 地址、驱动、显存、利用率、温度和不可纠正 ECC 计数，并读取可见的 NVIDIA/Xid、OOM 和段错误内核消息。`host.jsonl` 的 `collector_source` 记录数据源可用性变化。`kernel_fault.occurred_ts_s` 是从内核时间换算的发生时刻，`ts_s` 是采集时刻。并发请求共享同一组宿主机事件，判断关联时还应核对设备、worker 和时间。内核环形缓冲区发生覆盖时，轮询可能漏掉记录。

下表记录改造前日志的证据边界，对应既有测试产物。结构化事件适用于启用运行归档后收到的请求。

### 原有日志与历史数据

| 问题 | 现有证据 | 使用边界 |
|---|---|---|
| 哪个进程启动或退出 | `var/run/baseline/{control-plane,main,gateway}.log`，物理 worker 的 stderr 在 `var/run/dsx-*.log`、`var/run/llama-native-*.log` | 文件名里的 PID 来自启动子进程的 Python 进程。服务日志在重新拉起对应服务时以 `wb` 打开。Main 冷启动还会清空 `main-trace.jsonl` 和 important log |
| Main 看到了什么 | `var/trace/baseline/main-trace.jsonl` 中的 `request_identity`、PromptView、rollover、commit、finish/abort；同目录的 `main-important.log.txt` 给出生命周期摘要 | 普通 trace 使用引擎请求 ID。只有客户侧公共请求 ID 时，离线关联可能中断。准入拒绝发生在引擎请求创建之前 |
| 活跃请求是否取消 | 带原凭据的 `GET /v1/requests/{request_id}`，以及测试记录中的 `transport_closed`、`cleanup_acknowledged` | 状态有界保存在 Gateway 进程。返回的两个布尔值无法解释哪一个子请求、哪一个物理角色拖慢回收 |
| 能否在线查看提交 | SSE 响应头 `X-MM-Infer-Observation` 对应只读快照与事件查询。对象和游标有容量及时间限制 | 普通 JSON 响应当前只回传 `X-Request-Id`。观测句柄属于持有者凭据。索引中的 engines 覆盖为 `not_collected`。流观察器对成功终止主要识别 `[DONE]`，不能用其单独判定所有协议的终态 |
| 模型在何处耗时 | worker 的原生计数、可选 latency/performance trace、测试端 TTFT、GPU/PSS 资源采样 | 多个统计是进程累计值。并发请求之间不能用累计值相减归因。详细可视化可以含 prompt 片段、token 和分布，需与可共享日志隔离 |

**当前就能使用的回溯方法。** 以下命令在项目根目录读取已有的 128-token 测试结果。从响应体 ID 经 `request_identity` 找到完整引擎 ID，再查询同一条账本。复测后应将路径换成与用例同一次运行的 trace。

```bash
source configs/baseline.env.sh
trace=var/trace/baseline/main-trace.jsonl
case_file=var/results/phase2-review-fixes/contract/rollover.json
response_id=$(jq -er '.body.id' "$case_file")
engine_id=$(jq -nr --arg id "$response_id" \
  'first(inputs | select(.event == "request_identity" and .response_id == $id) | .request_id) // empty' "$trace")
if [ -n "$engine_id" ]; then
  jq -c --arg id "$engine_id" 'select(.request_id == $id and
    (.event == "subquery_rollover" or .event == "lifecycle_finish" or .event == "lifecycle_abort"))' "$trace"
  "$PYTHON_BIN" -m mm_infer.cli.diagnose --main-trace "$trace" --request-id "$engine_id"
fi
```

用上述留存数据回放，HTTP 200、usage 的 128 个输出 token、Main 的 128 个提交 token 和一次 finish 相符。现有通用诊断器同时返回 128 条 `CommitWithoutFusion` 并以状态码 1 退出。该 trace 缺少对应的原生逐步融合证据，所以能确认提交成功，融合状态应报告为未知。另两个用例 `contract/conflicting_budgets.json` 和 `batch/batch-disconnect.json` 保存了拒绝或回收结果，依靠其中的公共 ID 无法在该 Main trace 中直接定位。这三种情况适合作为日志改造的回归样本。

### 事件格式与请求关联（目标设计）

一次测试应能查到实际构建、一个公共请求派生的物理请求、最后确认完成的阶段，以及仍然缺失的证据。建议从本机 JSONL 和已有 `observability/` 读写模块开始。本节是完整目标契约。已接入的字段和查询方式以上述运行归档说明为准。

| 字段 | 写入者及语义 |
|---|---|
| `schema_version, event, severity, component, role` | 由事件定义约束类型和允许字段。角色区分 Gateway、ControlPlane、scheduler、DSX Main、llama Base、llama Domain 和测试客户端 |
| `run_id, process_instance_id, pid, seq, ts_s, monotonic_ns` | 启动器为一次部署生成 run ID，并传给所有子进程。单进程重启取得新实例 ID。以实例与递增 seq 去重和检测缺口，以 UTC 对齐测试记录，以同一进程的单调时钟计算时长 |
| `attempt_id, public_request_id, backend_id, response_id, engine_request_id, child_index` | Gateway 在准入前生成内部 attempt ID。路由时写公共 ID 到 backend ID 的映射，调度时绑定实际子请求，响应 ID 在可用时补记。拒绝请求允许后端字段为空。重试产生新 attempt。不同凭据可复用公共 ID，离线连接以 run、attempt 和显式映射为准 |
| `stage, operation_id, parent_operation_id, step_id, dispatch_id, subquery_id, view_id, canonical_index` | 各层按实际所有权填写。IPC 的发送与接收共享 operation ID。一个 batch dispatch 可关联多条子请求。父子关系用于还原重叠的 prefetch、Base 和 Domain 运算 |
| `outcome, duration_ms, error_code, retryable, cause_event_id` | 受控枚举描述结果。故障起点使用稳定错误码，外层转换为 HTTP 或协议错误时引用原因事件。未采集的数值用 null，数值 0 表示确实测得零 |

每个 producer 在已知请求或操作边界写入事件。例如，下列两行为简化的批量取消样例，省略时间戳等公共字段。重复收到同一 child 的回执时，按物理请求身份去重。

```jsonl
{"event":"child_cleanup_finished","attempt_id":"a1","child_index":0,"engine_request_id":"e0","outcome":"ok","cleaned_children":1,"expected_children":2}
{"event":"request_cleanup_finished","attempt_id":"a1","outcome":"ok","cleaned_children":2,"expected_children":2,"duration_ms":108}
```

### 采集位置与字段

已有的 identity、PromptView、rollover 和 canonical commit 事件保留原名和字段。下表列出建议补齐的边界，成功路径以每请求、每视图或每批摘要为主。排查单步融合时按 attempt 开启细粒度事件。

| 环节与落点 | 记录时机与必要字段 | 可定位的问题 |
|---|---|---|
| 启停、配置与资源，`scripts/start.sh`、process registry、affinity helper | 预检开始、模型与词表校验、各 worker ready、绑核结果、退出码/信号。启动清单保存 Git revision/dirty、有效配置摘要、模型/词表/worker 构建指纹、vLLM patch identity、物理 GPU UUID、显存余量、CPU 集和各服务启动耗时 | 端口冲突、模型或 tokenizer 装错、GPU 放置与绑核错误、worker 启动超时 |
| 测试客户端与 Gateway 准入，`tests/validation/`、`api/auth.py`、`api/validation.py` | 测试端保存用例 ID、客户端及版本、公开请求 ID、协议、流模式、开始时间、预期和实际结果。Gateway 在准入前建立 attempt，记录端点模板、鉴权结果、模型别名、输出预算、拒绝字段名、稳定错误码与 HTTP 状态 | 区分 401、模型名错误、4096 输出预算冲突、并发上限和请求未到达服务 |
| 路由与调度，`api/gateway.py`、`control_plane/`、`vllm_bridge/` | ControlPlane 在注册、健康和路由状态变化时写事件。Gateway 记录采用的快照版本、route、backend ID。调度端记录入队、首次 dispatch、子请求总数与索引、批大小、等待时间、已计算 token 数 | 路由拒绝、排队慢、批量请求遗漏、同步调度参数错误 |
| 模板、tokenizer 与上下文，`main/`、`domain/`、`tokenization/` | 记录实际模板与词表指纹、Main 输入/输出预留、逻辑视图策略与保留区间、规范起始索引、转换后 Base/Domain 各自的实际 token 数、各自物理上限、树路径/安全余量、rollover 原因与前后视图 ID | 区分 Main 的 256000 总额、3072 Main-token 逻辑视图和两个 16384 auxiliary-token 物理窗口。转换或特殊符号不匹配记录阶段、位置和错误码 |
| 物理引擎，`llama_cpp/dsx_worker.py`、`native_worker.py` 和 native backend | 区分 IPC 发送、首字节、帧读完、操作完成。DSX 记录 prefill 的 chunk 进度、decode/prefetch、KV 命中/重置、候选数、resident gather 原因、帧长、等待与执行时长。Base/Domain 分角色记录投影长度、树深/分支数、评分和 KV commit/abort 的结果 | 区分 GPU 计算、管道读取、前缀失配重放、辅助评分慢、子进程退出与二进制帧截断。worker 独立墙钟计时和调用方往返时间分别报告 |
| 融合、约束与提交，`native_backend.py`、`scheduler_bridge.py`、committer | 区分空差分、非空差分、权重为零、语法排除、负差分引起的全词表回退。记录实际权重、候选数、回退次数/字节/耗时、选词是否改变、Main canonical 范围及 Base/Domain 提交结果 | 判断 Domain 有无参与、权重是否生效、账本是否连续、哪一侧部分提交失败。按请求聚合，保留单步失败位置 |
| 工具与 JSON/SSE，`api/deepseek_v41_tools.py`、Responses adapter、proxy | 记录工具数量和类型、tool choice、parser/grammar 标识、完整调用个数、参数解析结果、修复开关及是否触发。记录上游 HTTP、首个内容事件、输出字节/事件计数、usage、finish reason 和协议终止事件类型 | 区分模型未发起调用、解析失败、协议转换错误和写客户端失败。OpenCode 等实际工具执行结果由客户端测试记录，按测试步骤关联后续请求 |
| 取消与资源回收，`api/lifecycle.py`、`execution/cancellation.py`、native lifecycle | 分别记录断连/显式取消/超时、标记发出、worker 首次观察及最后完成 chunk、在途 prefetch join、三角色释放、逐子请求回执、组确认和传输关闭。慢清理记录等待角色、预期/已完成子请求数、各阶段耗时 | 区分 SSE 关闭与物理回收，识别 8K prefill 的等待区间。以引擎侧事实生成回执事件，状态查询只读，避免轮询改变故障现场 |
| 测试结束与进程异常，资源采样器、测试 harness 和 supervisor | 每次测试记录首个失败断言、最后见到的事件、缺失的证据、退出码和归档索引。GPU 显存按 UUID 取样并注明整卡口径，CPU RSS/PSS 按项目拥有的 PID 取样，标记采样间隔与缺口 | 区分断言失败、进程崩溃、OOM 和采集器自身故障。崩溃中断的操作标为 incomplete |

### 写入、保留与内容保护

- **默认 summary。** 请求的准入结果、ID 映射、错误、回收、丢弃计数及终态均保留。成功的 IPC、融合细项按阶段累计计数、字节和耗时。与现有 canonical 账本共用提交事件，避免全量 logits、逐 token 文本和每个 SSE delta 在多个日志重复写入。debug 可按 attempt 或测试用例限时开启，建议上限 5 分钟，并在清单中记录选中的请求和采样设置。
- **写入与降级。** 将现有 `trace_writer` 的逐条同步打开文件改成每进程单写者和有界队列，进程启动后初始化，批量追加 JSONL。队列满先舍弃 debug，给错误与终态预留容量。记录 `dropped_by_level`、写入失败数和最后持久化的 seq。磁盘满或只读时向 stderr 限频报告，推理与取消继续执行，测试将这次采集标为 partial。正常退出限时刷盘，硬退出后读者保留完整行并标记尾行缺失。
- **文件与轮转。** 目标路径为 `var/trace/baseline/runs/<run_id>/`。启动预检前原子创建 run 目录，启动失败也保留清单。各进程写自己的分段，manifest 记录进程实例、角色、文件、起止 seq 和退出原因。活动 trace 的 inode 或分段变化应能被现有 RequestIndex 识别，旧路径和旧格式读者需要兼容。建议初始参数为每分段 64 MiB、运行日志总额 2 GiB、已关闭运行保留 7 天，按现场负载调整。清理仅处理清单内已关闭的运行分段，并给活动运行预留空间。
- **测试留证。** 每轮全栈测试在新的 `var/results/<experiment>/` 保存用例索引，记录 run、attempt、子请求集合、客户端版本、断言及覆盖状态。若复用已启动服务，多个用例共享 run ID，分别保存 case ID。失败时在停服或下一次启动前导出相关分段、经过字段筛选的资源时间窗和构建清单，记录文件大小与校验和。已有实验结果独立保存。
- **字段白名单。** 默认只记录计数、枚举、耗时、范围、受控标识和制品摘要。鉴权头、Cookie、环境变量值、观测句柄、原始异常正文、prompt、token 序列、工具参数/结果、schema 正文和完整 SSE 均排除。连接日志采用端点模板，避免访问日志把含句柄的 URL 落盘。外部自定义标识先校验和限长，向外分享时用运行内伪名替换。旧的原始诊断文件和 converter 可视化单独限权保存，共享归档只接收白名单字段。指标标签使用阶段、角色、协议和错误码，请求 ID 仅入日志。

### 故障定位与验收

| 测试出现的现象 | 首先比对的证据 | 验收判据 |
|---|---|---|
| OpenCode 报 400，或首 token 一直没有到 | 按 case → attempt 查准入、路由、首 dispatch、Main prefill、首个内容事件 | 每个拒绝有参数名与原因。成功请求可拆分排队、prefill 和首个内容送达时间。上游尚无状态记为 pending |
| 256000 临界请求失败，或 rollover 后输出变短 | 比对 Main 实际输入加预留、投影后两角色容量和 commit 区间 | 复测容量边界与多次 rollover。报告拒绝发生的角色、单位和限值。成功时客户端 usage 和规范账本一致 |
| 工具参数少一项，或 SSE 提前结束 | 比对 parser 结果、协议转换、最后 SSE 类型、来自客户端的工具调用记录 | JSON/SSE 各测正常和截断参数。Chat/Completions 核对 `[DONE]`，Responses 核对 `response.completed`，Messages 核对 `message_stop`。取消后没有正常终止事件 |
| 已断连但 GPU 仍在工作 | 查看触发源、最后 chunk、prefetch join、各角色及子请求回执，最后看组确认 | 混合取消、排队隔离、已结束子请求加排队子请求均覆盖。重复回执只计一次。延迟报告使用同一观察端计时，单独列出 prefill 和 decode 的 P95/max |
| 吞吐下降或看起来只有 Main 在工作 | 对照同一输入下的等待时长、稀疏差分、回退次数/字节、原生计数及 canonical commit | 对权重 0/1、空差分和强制语法回退分别验证。只有发现同一步互相矛盾的正向证据才报告执行错误。缺事件、计数不支持、日志被采样分别报告 `partial` 或 `not_collected` |
| 重启、日志写满或 worker 异常退出 | 对比进程实例、退出信号、最后 seq、writer 状态与测试归档完整性 | 在临时目录注入写失败、截断尾行、轮转及并发写。旧运行可读，丢失可见，故障不改变模型输出、取消行为和 HTTP 错误。用合成敏感值扫描全部可共享产物 |

实现时先覆盖**准入、关联、终态与归档**，用历史 JSONL 和合成双子请求对照验证身份映射与旧格式读取。随后在 native 调度、各角色 IPC 和融合处补计时，并将诊断器的覆盖判定接入同一事件定义。最终用当前 10×64 固定短窗基准做关闭新增采集与 summary 的配对测量，分别记录 TTFT、tokens/s、写入字节/请求和丢弃数。建议以多轮配对吞吐中位数下降不超过 3% 为初始验收目标，另报 TTFT 的绝对变化。该阈值与保留配额均为设计值，新增日志的开销需要实测。

## 源码导航

| 路径 | 职责 |
|---|---|
| `src/mm_infer/api/`、`control_plane/` | Gateway 与服务注册 |
| `src/mm_infer/cli/` | 服务及诊断入口 |
| `src/mm_infer/config/` | 严格单文件配置、模型选择及不可变配置对象 |
| `src/mm_infer/execution/` | 引擎注册、角色工厂、制品检查、manifest 到固定环境 ABI 的转换 |
| `src/mm_infer/tokenization/` | tokenizer 结构检测、语义指纹、GGUF ID 对齐、committer 适配入口 |
| `src/mm_infer/main/` | 请求账本、生命周期、融合与路由 |
| `src/mm_infer/domain/` | Domain runtime、converter hub、tree rounds |
| `src/mm_infer/llama_cpp/` | vLLM executor、DSX IPC、llama.cpp C++ worker、native rounds |
| `src/mm_infer/vllm_bridge/` | 固定 vLLM Hook ABI |
| `proto/`、`src/mm_infer/grpc/generated/` | 协议和生成代码 |
| `tokenizer_assets/phase3_scripts/` | committer、assigner 与编译扩展源码 |
| `tokenizer_assets/phase3_assigner_corpus/` | 当前 FM 索引及语料元数据 |
| `models/`、`var/runtime/`、`var/lib/`、`var/bin/` | 本地模型与运行制品 |
| `tests/unit/`、`integration/`、`contract/` | 维护中的回归测试 |
| `tests/validation/` | 显式 GPU/全栈验收，默认回归不执行 |

`MM_INFER_PHASE1_*`、`MM_INFER_PHASE2_*`、`MM_INFER_PHASE3_*` 仍是当前代码或固定 wheel
使用的接口名称。保留这些名称是 ABI 要求，不代表需要阅读阶段开发记录。

## 推理层边界

推理层可以 tokenize、校验模型能力和参数、确定性裁剪、预留输出预算、路由、调度、管理 KV
并输出流。Agent/Context 层负责会话语义、记忆、检索、重要性判断、摘要和工具编排。
本项目不调用另一个 LLM 改写上下文，不按语义决定保留哪些消息。规范约束见 `AGENTS.md`。

## 公共 Agent 协议与取消

Gateway 暴露单一融合模型，Chat/Responses/Messages 复用固定 vLLM 入口。
Responses 的函数命名空间和客户端历史形状在项目 API adapter 中处理；DeepSeek-V4.1 DSML
通过项目 parser 插件解析。required/named 工具及 JSON schema 的 grammar mask 参与最终融合选择，
不能先 commit 非法 token 再修正输出。工具在客户端执行。

`api/lifecycle.py` 在连接上游前登记请求，同时监听断连、主动取消和总期限。
`execution/cancellation.py` 将内部 route UUID 映射为本部署私有控制标记，独立于同步 forward IPC。
DSX 源码补丁在预填充安全边界与后台数据收集中检查标记；取消只停止新的模型工作，已提交工作先收敛。
运行时等待 Main prefetch，终止 Domain 请求及两个辅助 worker 状态，再写物理 cleanup ack。
Gateway 分开报告 transport close 与 cleanup ack；保留记录过期后仅删除已经确认清理的标记。
未确认的标记不会被错误删除。

固定 wheel 不包含本项目新增 API、parser 或 DSX 修改；其补丁清单保持独立。
接口约束与客户端实测范围见 [API 参考](openai-api-reference.md)。
