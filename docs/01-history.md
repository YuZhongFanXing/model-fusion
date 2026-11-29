# 融合推理演进时间轴

[返回总览](../README.md) · [机制说明](02-how-it-works.md) · [当前基线](03-current-system.md)

下表按**技术依赖与项目记录呈现的顺序**组织。阶段并不都对应精确日历日期，早期分支与后续实验也曾并行。数值应连同各自测试口径阅读。

| 阶段 | 大事件 | 小事件、暴露的问题和结果 |
| --- | --- | --- |
| 1. 同 Tokenizer 可行性 | Main、Base、Domain 共享 token ID 语义，建立逐 token 稀疏差分链路 | 先用空差分检查调度、采样和状态回传，再用受控差分证明 Domain 能改变 Main 选词。“空差分”是候选 ID 和差值列表为空，不是 Domain 给每个 token 一个零分。 |
| 2. 修正融合数值 | 从“能改选词”走向“改得有依据” | 早期把少量 top-logprobs 当作全词表，缺失位置补 `0.0`；另有缺失候选补人工低分，造成精确的 `±100` 大差值。后来改为校验真实候选分数、按稀疏支持集与概率质量处理差分，加入熵保护，并校验 tokenizer。 |
| 3. 接入服务引擎 | 形成 Gateway、Main、Domain Service 和 ControlPlane | Gateway 路由 OpenAI-compatible 请求；Main 执行生成和采样；Domain Service 同步 Base/Domain 的状态并返回 sparse diff。定制 vLLM 钩子需要在采样前融合、采样后提交。固定 wheel、补丁和运行时校验，避免不同版本混用。 |
| 4. 第一轮提速 | 识别出每 token 串行关键路径 | 原完整候选重评分让 Base 和 Domain 各做两次前向，共四次辅助前向；Main 还等待辅助路径。RCG 保存第一次前向 logits 并 gather 最终候选，减少至两次辅助前向；GPU PSF、MIG 隔离和异步重叠继续缩短关键路径。 |
| 5. 异步正确性修复 | 并行后的状态必须精确归属当前请求和步骤 | “最新 logits”单槽可能被其他 forward 覆盖；prefix cache 与 chunked prefill 会让逻辑步数和物理计算进度不同。改用 `(request_id, step_id, dispatch_id)` 绑定差分、generation 绑定驻留分数并一次性消费、同请求分块顺序等待。Gateway 逐个转发可读 SSE chunk，修正首 token 测速边界。 |
| 6. 跨 Tokenizer Phase 3 | Main 与 Base/Domain 不再共享 token ID | 增加 token 原始字节映射、候选树、概率质量转换、规范输出账本和重建逻辑。早期离线回放及 Domain 自选 top-1 不能代表真正在线融合，于是改为每步 Main 前向、辅助计算、融合采样和最终 token commit 的在线验证。 |
| 7. 跨 Tokenizer 引擎化 | 将算法状态机接入实际推理生命周期 | 处理 Main prompt/KV 边界、生成段尾部、特殊 token、树 forward、prefix cache、分块 prefill 和多进程生命周期。建立正式数据集、确定性测试和质量/成本诊断；高预算 top-k 与树参数扫描暴露 CPU 与前向成本，不能靠无限加大候选数解决。 |
| 8. 量化与运行交付 | 压低多模型常驻的权重显存 | 定制 DomainV2 经 AWQ 缩放校准、GPTQ 四位量化并保存为 W4A16；Main/Base 也有各自量化版本。一次 Phase 3 组合的加载显存合计从 `38.53 GiB` 到 `15.83 GiB`，但不代表整个服务的显存峰值，也不能宣称质量无损。 |
| 9. DSX 与 Agent API | 当前 DSX Main + llama.cpp Base/Domain | DSX 执行 DeepSeek Main；辅助模型通过 llama.cpp 执行。跨 tokenizer 稀疏融合继续保留，Gateway 扩展 Chat/Responses/Messages、工具调用、长上下文、取消和运行归档。客户端工具闭环已经验证；生产网络开放与安全配置仍由部署决定。 |

## 为什么推理加速很难

早期的真正瓶颈是**完整生成路径**，而不是某个融合公式的 CPU 时间：Base/Domain 两阶段重评分、Main 等待、两路模型同卡争资源、RPC 与 Gateway 缓冲都叠在每个 token 上。RCG 通过驻留分数减少前向次数；异步把当前步 Main 前向与辅助前向重叠；MIG 让两个辅助进程有独立资源边界；GPU PSF 减少分数往返。每一步都必须保持原始候选分数和当前生成状态的对应关系。

在早期 Qwen 同 Tokenizer 栈的统一测试中，串行 CPU Fusion 为 `5.2156 tok/s`；异步 RCG + GPU PSF、三模型 prefix cache、持久 dispatch 与正确性修复合并后的完整链路为 `26.9343 tok/s`。后者是在固定 prompt、64-token 输出、预热和 10 轮复测下获得的，不是任意长度和任意模型的保证。辅助前向、通信、采样与提交仍在关键路径；只测双 MIG 单阶段得到的约 `34 tok/s` 不等于完整融合可以达到该速度。

## 为什么跨 Tokenizer 后又要重新验证

同 Tokenizer 时，三个模型对同一个 token ID 的含义一致，可以直接比较候选。跨 Tokenizer 后，一个 Main token 可能需要多个辅助 token 表示，也可能跨字节边界。系统必须把 Main 的规范前缀转换到辅助模型空间，评分后把概率质量映射回 Main 候选；Main 的最终选词还要在不同物理状态中正确提交。原型脚本中的离线回放、错误的 prompt/KV 边界和文本 `decode()` 往返都曾掩盖实际状态问题，因此后续测试改成真正的三模型逐步在线运行。

## 量化与当前 DSX 的关系

量化阶段证明可以明显降低**模型加载**所需显存，但不解决 KV cache、CUDA 图、运行时和长上下文的全部显存问题。量化前后的领域模型也发生过替换，相关数字不是严格的同权重服务峰值对照。当前 DSX 部署采用另一组模型与引擎，不能把上述 Phase 3 的 `15.83 GiB` 外推为它的部署需求。

## 资料线索

- 同 Tokenizer 与提速：本地 `jmuse-fusion/README.md`、`提速方案/初代推理问题与提速方案总结.md`。
- 跨 Tokenizer 验证：本地 `jmuse-fusion/tokenizer方案/Phase3_算法跑通后追加工作复盘.md`、`Phase3_vLLM前验证工作总结.md`。
- 量化：本地 `jmuse-fusion-quantization/README.md` 及评测报告。
- 当前系统：[DSX 分支 README](https://gitlab.jmuse.cn/developers/jmuse-fusion/-/tree/feat/dsx-agent-interrupt-256k?ref_type=heads) 及其中的 `docs/project-technical-document.md`、`docs/implementation-summary.md`。
