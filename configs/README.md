# 当前部署配置

`local.yaml` 是当前唯一部署 manifest，决定实际模型、推理引擎、tokenizer、设备和窗口。
`baseline.env.sh` 提供隔离 Python、动态库构建路径和已验证的执行优化开关。从项目根目录执行：

```bash
source configs/baseline.env.sh
bash scripts/start.sh --dry-run
bash scripts/start.sh --check
```

配置选择顺序为 `--config`、`CONFIG`、`MM_INFER_CONFIG`、`configs/local.yaml`。
YAML 为严格 `version: 4` 单文件结构，不支持 include、继承或隐式字典合并。

| 配置部分 | 职责 |
|---|---|
| `common` | 地址、部署目录、active Domain、协同策略和 protocol v3 |
| `main.execution` | 实际 Main GGUF、引擎、worker、tokenizer、GPU 和 DSX 专有预算 |
| `domain.base.execution`、`domain.domains[].execution` | 实际辅助 GGUF、引擎、worker、tokenizer、GPU、context 和 sequence slots |
| `common.native` | GPU 可见集合、辅助逻辑视图预算、候选树、特殊符号映射、FM 索引与扩展 |
| `main.model`、`main.vllm` | 公共身份、metadata、chat template 和 vLLM 调度参数 |
| `domain` 其他字段 | 注册信息、PromptView、SubQuery 与兼容 runner 配置 |
| `baseline.env.sh` | 解释器、依赖覆盖层、CUDA Graph、序列复制、KV/prefetch 等实现开关 |
| `locks/vllm-runtime.json` | mminfer28 版本、wheel 身份及安装文件哈希 |
| `templates/` | 当前 Main chat template |

YAML 中 Main 的 Qwen metadata 目录用于 vLLM 调度元数据。实际模型与 tokenizer 由
`main.execution` 决定；`start.sh --dry-run` 展示最终配置和命令。native backend 不启动独立 Domain gRPC。

## 内部配置检查与扩展

```bash
"$PYTHON_BIN" -m mm_infer.cli.start_plan --config configs/local.yaml --format json
```

报告包含各角色执行参数、适配器版本和静态能力、launcher 哈希、tokenizer 文件/语义指纹、
GGUF 词表指纹、明确声明的词表差异和最终 ABI 环境值。此命令不加载模型到 GPU。
launcher 哈希只标识包装器；权重与真实 worker 制品哈希见 `models/baseline-artifacts/`。
加载时另行核对 worker health 及实际 logits 词表长度，静态声明不等于新模型已验收。

`execution` 相对路径以项目根目录解析。显式 YAML 值优先于同名旧环境变量，并翻译成固定
wheel 使用的环境 ABI。子进程校验 manifest 指纹，启动期间修改配置会要求重新启动。
未声明 `common.native` 的已有 v4 测试/兼容配置保留原行为；不允许只声明部分 execution。

当前引擎为 `dsx`（Main）和 `llama_cpp`（Main/Base/Domain）。DSX 的 `rank`、`chunk`、
`arena_gb`、`main_gb`、`aux_gb` 与 llama.cpp 的 `sequences` 分别校验，不互相套用预算。
`gpu` 是 `common.native.visible_devices` 中的逻辑索引。新引擎在
`src/mm_infer/execution/registry.py` 注册工厂、角色和能力，并扩展严格参数校验及契约测试。
当前 sparse Main 与 prefetch 组合只验收 DSX；未来引擎不能仅改名称就获得这些能力。

tokenizer `adapter` 支持 `byte_level_bpe` 或 `auto`（目前只识别该结构）。不支持的模型类型、
decoder、pre-tokenizer、normalizer、byte fallback 或 dropout 会在加载前失败。
配置可用 `sha256` 固定 `tokenizer.json`，报告同时记录 `tokenizer_config.json` 的语义影响。
Base/Domain 必须具有相同编码语义，包括 merges、normalization、added token 和特殊角色。
新 tokenizer 在 `src/mm_infer/tokenization/` 增加结构检查和 committer 工厂，再验证 converter/assigner 契约。

`added_tokens` 默认为 `reject`：拒绝未经适配的普通 added token。当前模型显式使用 `atomic`，
将其登记的 added ID 按既有 committer 规则作为原子符号；这不表示已支持任意普通 added token。
`gguf_aliases` 只允许列明控制符 ID 的 GGUF 名称差异，普通文本 ID 错配仍报错；
`gguf_padding` 仅允许辅助词表末尾精确数量的 `[PAD{id}]`。当前 V4.1 tokenizer 与 Main GGUF 全部 129280 个 ID 一致，无需别名；辅助各有 243 个填充 ID。
Main→辅助结构符号在 `common.native.special_tokens` 显式映射，`null` 表示明确丢弃；
同名符号直接映射，未知符号报错。`{text: "..."}` 可将角色符号投影为多个辅助 tokens，
前缀与增量生成使用同一规则。该映射不是 Agent 工具协议解析器。

`common.native.logical_context` 是 **Main token 单位**的辅助 PromptView 上限，
`execution.context` 是每个物理模型自己的 token 单位。原生运行时读取 YAML 的 PromptView/SubQuery，
投影后按实际辅助 token 数检查初始前缀、树路径和 commit，并保留 tree depth + next-token 余量。
当前超出实际物理容量会明确失败；256000 Main 总上下文已完成容量测试，跨 tokenizer 膨胀下的迭代收缩尚未实现。

| 资源 | 当前值 |
|---|---|
| Gateway / Main / ControlPlane | 18130 / 18132 / 19390 |
| runtime / trace | `var/run/baseline` / `var/trace/baseline` |
| 公共上下文 | 256000 Main tokens，包含输出预留 |
| DSX / Base / Domain 物理上下文 | 262144 / 16384 / 16384 个各自 tokenizer 的 tokens |
| DSX 主设备 / 辅助专家设备 | GPU0 / GPU1，aux 50 GB |
| Base / Domain | 均使用 GPU1 |
| vLLM prefix cache / 跨请求 DSX KV | 关闭 / 关闭 |
| fusion_weight / TFS z | 1.0 / 0.99 |

这里不能用通用 dual-vLLM 的显存比例推算 DSX 实际驻留。上下文、模型、候选树及硬件分配改变后
必须重新验收，不能沿用当前吞吐结果。令牌过滤、参数限制和配置组合由 loader/启动预检校验。

`tests/fixtures/configs/` 是配置与协议回归的合成输入，包含远程、同 tokenizer 和跨 tokenizer
测试场景，不是可运行的部署选择。凭据只放环境变量，不写入配置或结果文件。

## Agent API 部署

`common.services.gateway` 使用 `fusion_model: dsx-fusion`、`greedy_only: true`、
`max_active_requests: 32` 和 `proxy_timeout_s: 1800`。`api_key_env` 指向可选密钥环境变量。
输出上限由 SubQuery 窗口与次数推导，当前为 4096；公共输入加输出受 256000 限制。
协议与客户端配置见 [API 参考](../docs/openai-api-reference.md)。

Main 使用 `mm_deepseek_v41` parser 插件和 `deepseek-v41-chat-template.jinja`。
模型 tokenizer 来源与哈希固定在 `locks/deepseek-v41-tokenizer.json`。
DSX chunk=4096；启动读取 GGUF 的层数、滑窗和候选层，确保 chunk 覆盖 decoder cone（本模型为 2432）。
物理 ctx 增大后保留 Main 6 GB 余量，arena 上限 40 GB；驻留量由 DSX 根据实际资源决定。
