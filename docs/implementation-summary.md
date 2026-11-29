# 当前验证基线

验证日期：2026-11-18。Main 为 DeepSeek-V4.1-Flash-1017-dsx-t16 GGUF（DSX），
Base/Domain 为 Qwen3.5-9B Base-grease-v2 / Domain-grease-v2 Q4_K_M GGUF（llama.cpp），
vLLM mminfer28 调度。硬件为 2×A100 80GB PCIe，MIG 关闭；测试保留其他 GPU 工作负载。
维护输入为 `configs/local.yaml` + `configs/baseline.env.sh`。

## 已验证配置

- 公共模型为 `dsx-fusion`，文本贪心生成，最大总上下文 256000 Main tokens。
- DSX 物理 context=262144、chunk=4096，覆盖本模型 2432-token decoder cone。
- 容量和短窗吞吐基线使用 512 Main-token 逻辑视图和 64-token SubQuery。最近一次 Harness GPU 实测使用
  2496 Main-token 逻辑视图和 2048-token SubQuery，两次的 Base/Domain 物理窗口都是 8192 auxiliary tokens。
  下一次启动采用 3072 Main-token 逻辑视图和每个辅助模型 16384 auxiliary tokens 的物理窗口。扩窗依据与验证范围见下节。
- V4.1 tokenizer 的 129280 个 ID 与 Main GGUF 完全一致；辅助 tokenizer 248077 个 ID，
  两个 GGUF 各有 243 个显式允许的尾部 padding ID。普通 added tokens 使用 atomic 策略。
- 角色符号可显式映射为辅助 token 序列。裁剪截断 UTF-8 时保留原始字节，不插入替代字符。
- 必要时从 DSX 当前驻留前缀 gather 全词表分数，保持集外赢家判定；语法掩码作用于融合后的选择。
  不重复执行同一前缀 forward。随机采样尚未启用。

## Harness 实测：prefill、辅助窗口与显存分配

2026-11-20 的 8 条 Harness 工具请求，每条都携带 36 个工具定义、申请 4096 个输出 tokens。DSX Main 首次处理前缀的加权吞吐为 **796 Main tokens/s**。Qwen Base 和 Domain 首次评分的有效吞吐分别为 **36.2 和 36.1 Qwen tokens/s**。两条路径并行。8 条请求里，7 条的 DSX 首次前缀处理比两个辅助 worker 的首次评分都慢，另 1 条的首段输出等待辅助评分完成。本轮 8 条工具请求共输出 3922 个 tokens，只有最长的一条在第 2048 个 token 处换窗，边界间隔为 9.00 秒。[网关事件](../var/trace/baseline/runs/20261120T110032Z-6a74de28543e/events-2175889.jsonl) · [worker 事件](../var/trace/baseline/runs/20261120T110032Z-6a74de28543e/events-2173258.jsonl) · [Main 提交账本](../var/trace/baseline/runs/20261120T110032Z-6a74de28543e/main-trace.jsonl)

### 首段输出耗时

| 请求 ID 前缀 | Main 输入 tokens | DSX 首次前缀处理（秒） | Main tokens/s | Qwen 前缀 tokens | Base / Domain 首次评分（秒） | 网关首段正文（秒） |
|---|---:|---:|---:|---:|---:|---:|
| b10ab317 | 10661 | 12.97 | 822 | 454 | 12.47 / 12.56 | 13.05 |
| 97443cc8 | 11048 | 9.72 | 1137 | 448 | 12.53 / 12.59 | 12.81 |
| e7b1e477 | 15342 | 26.71 | 575 | 461 | 12.62 / 12.64 | 26.81 |
| 041cdef0 | 15766 | 12.81 | 1230 | 459 | 12.23 / 12.22 | 12.92 |
| 324b4df0 | 21093 | 35.38 | 596 | 468 | 13.56 / 13.56 | 35.50 |
| 1c246715 | 28175 | 40.62 | 694 | 439 | 11.74 / 11.74 | 40.81 |
| 6559f106 | 30792 | 33.61 | 916 | 489 | 14.41 / 14.41 | 33.77 |
| d51461a5 | 33543 | 37.18 | 902 | 448 | 11.71 / 11.77 | 37.35 |

按 attempt ID 关联日志，取每条请求第一次 `main.prepare_prefix` 和第一次 `base.tree`、`domain.tree` 的 worker 墙钟耗时。Main 合计 166420 tokens / 208.99 秒，两个 Qwen worker 各收到 3666 tokens，累计耗时分别为 101.27 和 101.49 秒。首次树评分含前缀计算、评分和 IPC。这些数值是应用层实测，两种 tokenizer 的单位不同。Qwen 的 Q4 混合模型使用 `n_ubatch=1` 以保持分支状态复制的正确性。[Base 运行日志](../var/trace/baseline/runs/20261120T110032Z-6a74de28543e/llama-native-base-2173258.log) · [llama.cpp 适配实现](../src/mm_infer/llama_cpp/native_worker.cpp)

首段正文取 `first_content - gateway_received`，8 条请求的中位数为 **30.29 秒**。本部署关闭 DSX 跨请求 KV 复用，工具定义和追加的会话历史会进入后续轮次的 Main prefill。长度接近的输入也有明显速度差异，现有日志只能定位到 worker 操作。另有一条并发到达的 141-token 无工具请求，到首次 worker 调用已等待 41.59 秒，首段正文耗时 45.22 秒。该请求和两条服务端探针单独计数。[部署环境](../configs/baseline.env.sh) · [运行归档](../var/trace/baseline/runs/20261120T110032Z-6a74de28543e)

### 两张 A100 的实际分配

2026-11-20 11:15 UTC 按本 manifest 停止服务。以下为停机前后 `nvidia-smi` 的现场读数，单位为 MiB。本次 176 个整卡采样中的显存峰值与停机前读数一致。停机后项目进程和服务端口均已退出，另两个原有 GPU 进程仍在运行。[整卡采样](../var/trace/baseline/runs/20261120T110032Z-6a74de28543e/host.jsonl)

| 设备 | 停止前已用 / 空闲 | 停止后已用 / 空闲 | 已释放 | 停机前进程归属 |
|---|---:|---:|---:|---|
| GPU0 | 75584 / 5467 | 1442 / 79609 | 74142 | 跨卡 DSX 进程在 GPU0 占 74108 |
| GPU1 | 67604 / 13447 | 1494 / 79557 | 66110 | 同一 DSX 进程占 48870，两个 Qwen 进程各占 8010，另一个随项目退出的进程占 1190 |

DSX 在 GPU0 放置 7433 个专家（63.3 GB），在 GPU1 放置 5898 个专家（50.0 GB），另用 17.7 GB 主机锁页内存。这里保留 DSX 日志的十进制 GB 单位。GPU1 上每个 Qwen worker 的模型缓冲区为 5956.55 MiB，注意力 KV 为 256 MiB，循环状态为 1005 MiB，计算缓冲区为 87.34 MiB。驱动和其他分配也占用进程显存。8 条工具请求在首段输出前共覆盖 41 个整卡采样点，GPU0/GPU1 平均利用率为 44.1%/62.0%，输出期间 73 个点为 56.5%/61.5%。采样覆盖设备上的所有进程，约每 5 秒一次。[DSX 放置日志](../var/trace/baseline/runs/20261120T110032Z-6a74de28543e/dsx-main-2173258.log) · [Domain 缓冲区日志](../var/trace/baseline/runs/20261120T110032Z-6a74de28543e/llama-native-domain-2173258.log)

### 下次启动的窗口与资源选择

已将逻辑视图从 **2496 调为 3072 个 Main tokens**，并把两个 Qwen worker 的物理窗口从 **8192 调为 16384 个 Qwen tokens**。每段最多生成 2048 个 Main tokens，公开输出最多 4096，总上下文为 256000。逻辑视图决定辅助模型能看到多少输入，物理窗口给重新分词后的前缀、生成内容和候选树留空间。[部署配置](../configs/local.yaml)

| 每段预留 2048 输出时 | 已测配置 | 下次启动 | 更大逻辑视图的对照 |
|---|---:|---:|---:|
| 逻辑视图（Main tokens） | 2496 | 3072 | 4096 |
| 可见输入，含省略标记 | 439 | 1015 | 2039 |
| 辅助首次评分 | 实测 11.7–14.4 秒 | 粗估 28–31 秒 | 粗估 56–63 秒 |

估算使用本轮的投影倍率（439 个 Main tokens 投影为 439–489 个 Qwen tokens）和 Domain 加权速度 36.1 tokens/s，仅用于评估延迟量级。Main 与辅助模型可重叠运行，表中耗时不能直接加到 DSX 耗时上。输出预留较小时可见输入还会增加，例如预留 128 时，新配置可用 2935 个输入位置。

离线验证用项目的 `head_tail_v1` 策略裁剪了 15000-token 输入。新配置在完整输出预留下保留开头 32 个、末尾 977 个 Main tokens，中间用 6-token 省略标记衔接。已测配置的对应末尾是 401 个，新配置多保留 **576 个最近的输入 tokens**，可覆盖更多近期工具结果。长历史中间仍有被裁剪的内容。两套本地 tokenizer 对重复 2200 次的 `2026` 分别得到 2934 个 Main tokens 和 8800 个 Qwen tokens，说明在部分输入上扩大物理窗口也有实际用途。当前实现会检查真实投影长度，超限自动缩窗仍待实现。[视图构建](../src/mm_infer/main/prompt_view.py) · [投影容量检查](../src/mm_infer/domain/phase3_setup.py)

GPU 放置继续使用 **GPU0 承载 DSX Main，GPU1 放置 50 GB DSX 专家及 Base/Domain**。GPU0 在实测部署中仅余 5467 MiB，迁入一个已占 8010 MiB 的 Qwen worker 至少差 2543 MiB，还要额外重排 DSX 专家并预留峰值。GPU1 有 13447 MiB 可用，更适合先给辅助上下文增加容量。按注意力 KV 容量与长度成比例作预算，物理窗口翻倍时两个 worker 的 KV 合计预计增加约 **512 MiB**。实际总增量还取决于计算图与运行时工作区。DSX 的 `main_gb=-6` 给主卡专家分配留出约 6 GB 余量，`aux_gb=50` 控制 GPU1 专家预算，`arena_gb=40` 是主机内存预算。[DSX 分配实现](../var/build/dsx-agent/source/nvidia/src/gpumodel.rs)

服务在本次分析后保持停止。新配置已通过离线加载、启动计划解析和视图预算检查，776 项 CPU 环境回归测试通过。首段延迟、峰值显存和任务质量尚待 GPU 实测。下一次对照使用相同的工具定义、输入、输出预算和贪心参数，在已测配置与新配置上分别执行同一批任务。重点比较工具参数正确率、最近工具结果引用准确率、最终测试通过率，并同时记录 TTFT、首次辅助评分和换窗停顿。这样可以判断额外 576 个输入位置带来的质量收益是否值得延迟成本。

## 长上下文容量

每项均为真实 GPU 融合请求，输入为重复普通 token，预留并实际生成 16 tokens；检查 Main usage
与总预算完全一致，且 SSE 正常结束。此测试证明容量，不证明长文检索、推理或工具任务质量。

| Main 总预算 | 输入 tokens | 输出 tokens | 首文本 token | 总时间 |
|---:|---:|---:|---:|---:|
| 8192 | 8176 | 16 | 9.93 s | 10.76 s |
| 32768 | 32752 | 16 | 17.46 s | 18.44 s |
| 65536 | 65520 | 16 | 46.46 s | 47.60 s |
| 131072 | 131056 | 16 | 142.21 s | 143.70 s |
| 256000 | 255984 | 16 | 465.84 s | 467.94 s |

证据：`var/results/phase2-agent-validation/windows/`。输入包含输出预留，不能再额外申请 256000 输入。
容量实验采用 decoder-cone 配置与 V4.1 tokenizer；后续 worker 补丁增加后台取消检查，未改变正常推理数学路径。

## 实际 Agent 工具任务

每个客户端使用独立临时目录，读取含错误的 `calc.py` 和 unittest，实际调用工具修改函数、运行测试、
回传工具结果并给出最终答复。验证脚本另外执行测试并检查文件内容。所有工具执行发生在客户端。

| 客户端 | 协议 | 版本 | 完成耗时 | 结果 |
|---|---|---|---:|---|
| Codex CLI | Responses HTTP/SSE | 0.169.1 | 95.19 s | 完成读取、修改、测试、答复 |
| Claude Code | Messages | 2.1.218 | 118.54 s | 完成 Bash/Edit、测试、答复 |
| OpenCode | Chat Completions | 1.18.31 | 136.35 s | 完成读取、修改、测试、答复 |

证据位于 `clients/real-v4/{codex,claude}/`、`clients/real-v5/opencode/`（相对于上述结果根目录）。
这些是小型代码任务，耗时包含客户端启动、工具执行和多次模型请求，不是纯解码吞吐。
Claude 使用 bare 模式和限定工具集；Codex 使用独立配置并关闭 multi-agent/goals。
默认插件、MCP、custom/freeform tools、交互界面的每种停止/续接方式尚未逐项验收。

另外已通过实际请求验证普通 Chat/Responses/Messages JSON、Chat 工具 JSON/SSE、中文参数与整数类型、
named tool grammar、JSON schema。详细请求与响应保留在 `protocol-canary.json`、`grammar-canary.json`、
`stream-tool-canary.json`。API 的已知限制见 [API 参考](openai-api-reference.md)。

## 取消与回收

本机双 A100 的 100 次请求覆盖三个协议、JSON/SSE、预填充和解码。50 次主动取消，
50 次仅关闭客户端连接，全部通过 GET 查询取得传输关闭和物理清理确认。每 10 次取消后均通过短请求。
双 prompt Completions 在第一条输出后断连，0.108 秒确认整组回收。单独取消排队请求在
0.523 秒取得确认，另一请求生成完整 128 tokens。耗时从客户端发起停止开始计，含轮询延迟。
原始结果见 `var/results/phase2-review-fixes/{cancel,batch,queued}/`。

- 100 次回收耗时的 P95 为 **7.973 s**，最大为 **8.072 s**。P95 取排序后的第 95 个样本。
- 解码阶段通常约 0.1–0.4 s；8K 预填充取消约 8 s。
- **计划中的预填充取消 5 秒目标未达到**。当前只能声明已支持协作式停止及清理确认，不能承诺 5 秒内回收。
- 物理 cleanup ack 在 Main 在途 prefetch、Domain 与辅助请求清理后产生。权重和固定分配的 KV arena
  继续驻留，不能以整卡显存归零判断单个请求已回收。

DSX 补丁包含 chunk/layer 边界和 Engram 后台线程检查；已提交 CUDA 工作和存储读取仍需完成。
继续优化应以端到端清理证据为准，不能仅凭代码中存在取消检查宣称延迟达标。

## 当前短窗吞吐

最终维护配置使用固定中文 prompt、temperature=0、seed=20260815、关闭 thinking，
预热 1×64 tokens 后串行运行 10×64 tokens；测量期间没有并行运行 CPU 或其他 GPU 测试。

| 输出 tokens | 正式运行总时间 | HTTP/SSE 端到端吞吐 | 平均首 token |
|---:|---:|---:|---:|
| 640 | 46.617 s | **13.729 tokens/s** | **0.699 s** |

当前 DSX 全词表回退传输一帧 517120 字节的驻留 float32 分数。
同一短窗基准的修复前测量为 3.744 tokens/s。原始结果分别位于
`var/results/phase2-review-fixes/benchmark.json` 和 `var/results/phase2-agent-validation/benchmark-maintained.json`。

## 资源

32K 至 256000 长窗实验采集 468 个样本，间隔为 1 秒休眠加采样耗时。

| 指标 | 实测峰值 |
|---|---:|
| GPU0 整卡显存 | 75588 MiB / 73.816 GiB |
| GPU1 整卡显存 | 65996 MiB / 64.449 GiB |
| 本项目服务 PSS | 31.398 GiB |
| 本项目服务 RSS | 32.672 GiB |

GPU0 数据含原先存在的约 1.4 GiB 工作负载；PSS/RSS 只统计本项目拥有的服务进程。
DSX 驻留专家为 GPU0 7432 个（63.3 GB）、GPU1 5898 个（50.0 GB），CPU pinned arena
2030 个（17.7 GB），这里 GB 使用 worker 日志单位。没有将 dual-vLLM 百分比分配套用到 DSX。

## 验证边界与证据

原始证据根目录为 `var/results/phase2-agent-validation/`，其中失败探索保留为失败记录，不能计入通过项。
原始 `var/results/baseline/` 不覆盖。测试服务已按本 manifest 停止；未停止原有 GPU 工作负载。当前回归与复现命令见 [验证说明](../tests/validation/README.md)。
771 项 unittest 通过。双 A100 验证了中文/emoji 长输入、128-token rollover、JSON schema、
不支持的 logprobs 和预算字段的 400 响应、总预算超过 256000 的拒绝，以及 JSON/SSE 工具调用参数一致。
本轮证据位于 `var/results/phase2-review-fixes/`，256000 容量和三个真实客户端任务的实测记录见上文。
最终 trace 核对 16 个成功请求、995 个输出 tokens：canonical index 连续，正常 finish，
两个 128-token 请求均跨越一次 SubQuery。证据与源码身份索引为 `accepted/`。
固定 protobuf 与 vLLM patch/runtime identity 通过维护入口检查；DSX 单独记录补丁与重建二进制身份。

辅助物理容量按投影后的真实 token 数校验；跨 tokenizer 膨胀超限时当前明确失败，
尚未实现基于投影计数的迭代收缩。未来 Domain/tokenizer/引擎组合必须重新通过词表、字节投影、
树路径、commit、取消、窗口和真实任务测试，不能从本组合推导通用兼容。

当前 native sparse 通用 `fusion_count`/work accounting 不完整；融合验收需结合 native counters
和 canonical commit 账本。单并发结果不能外推并行批量吞吐。长窗检索质量、默认客户端完整功能、
长期资源稳定性和预填充取消延迟优化仍需进一步验证。

## 启用运行归档的 OpenCode 验证

2026-11-20 在同一台双 A100 服务器上运行 OpenCode 1.18.31。Build 与 Title 均使用温度 0。
客户端读取两个文件，修复加法并执行测试，独立复核通过 1 项测试。最终客户端任务耗时 224.14 秒。
批量断连用例中两个子请求均留下物理回收记录，客户端在 0.212 秒确认整组清理。
重启后原运行目录仍可按公共 ID 查询，单请求详细采集探针记录了 62 个阶段样本。773 项默认回归通过。

启用阶段摘要时，固定中文短窗测量为 7.143 tokens/s（预热 1×64，正式 10×64）。
此前相同脚本的记录为 13.729 tokens/s。两次测量在不同日期进行，尚未取得同负载的开关对照，
新增日志本身的吞吐开销仍待单独量化。原始结果位于 `var/results/log-system-opencode/`。
