# 在 OpenCode 中使用 DSX 融合推理服务

本指南适用于本项目验证的 OpenCode 1.18.31。地址为 `http://127.0.0.1:18130/v1`，API 模型名为 `dsx-fusion`，在 OpenCode 里选择 `fusion/dsx-fusion`。当前部署由本机 GPU 提供推理，Gateway 没有按 token 扣费或结算功能。响应中的 usage 是 token 用量。租用 GPU 产生的费用取决于服务器合同。

## 连接并开始工作

1. 在 GPU 服务器检查服务。如果已启动，可直接进入第二步。

   ```bash
   cd /root/project/mm-infer-poc
   source configs/baseline.env.sh
   bash scripts/status.sh
   curl -fsS http://127.0.0.1:18130/v1/models
   ```

   状态应包含 `gateway_status=healthy`、`vllm_backend=healthy`，模型列表应含 `dsx-fusion`。如果服务已停止，按[项目启动说明](../README.md#启动)加载模型并完成 CPU 绑核。

2. 在新的终端进入想让 Agent 处理的代码目录，加载客户端配置。

   ```bash
   export OPENCODE_CONFIG=/root/project/mm-infer-poc/configs/opencode.json
   export MM_INFER_API_KEY=local-test
   opencode --version
   opencode models fusion
   opencode --model fusion/dsx-fusion --agent build
   ```

   `opencode models fusion` 应显示 `fusion/dsx-fusion`。默认本机部署使用客户端占位值 `local-test`。若 Gateway 已启用鉴权，通过环境变量设置实际密钥，调用模型列表接口时也携带同一 Bearer 凭据。配置使用单数 `provider`、`@ai-sdk/openai-compatible`、温度 0 和客户端 function tools。输入、工具定义、历史及预留输出共用 256000 Main tokens，每次生成最多 4096 tokens。

3. 如果要处理自己电脑上的代码，在电脑上执行下列命令，将 `gpu-server` 换成已有 SSH 主机别名。保持隧道运行。

   ```bash
   scp gpu-server:/root/project/mm-infer-poc/configs/opencode.json ~/opencode-fusion.json
   ssh -N -o ExitOnForwardFailure=yes -L 18130:127.0.0.1:18130 gpu-server
   ```

   在电脑的新终端进入本地代码目录，设置 `OPENCODE_CONFIG="$HOME/opencode-fusion.json"` 和 `MM_INFER_API_KEY` 后运行第二步的 OpenCode 命令。模型在服务器上运行，读取文件和执行命令发生在启动 OpenCode 的电脑上。

## 建议按顺序尝试的问题

| 目的 | 在 OpenCode 中输入 | 怎样判断通过 |
|---|---|---|
| 检查连接和流式响应 | “只回答一行：2 + 3 等于几？” | 看见正常结束的回答，结果为 5 |
| 检查工具与结果回传 | “请列出当前目录，读取 README 的第一段，告诉我实际使用的路径并引用其中一句。” | 界面出现目录和读取工具，路径与文件内容可核对。工作目录需有 README |
| 检查修改和真实测试 | 在一次性目录准备下方示例，然后输入“读取 calc.py 和 test_calc.py，只修改 calc.py 修复 add。运行 python3 -m unittest -v，告诉我测试名称和结果。” | 文件发生预期修改，工具实际运行测试，至少 1 项测试通过。退出后自行重跑可得到同样结果 |
| 检查打断与后续请求 | “把 1 到 300 每行写一个数字。”流式输出时使用界面的停止操作，再问“7 × 8 等于几？” | 第一条停止，第二条回答 56。检查原请求时间线是否出现取消与清理事件。预填充阶段基线回收约需 8 秒 |
| 检查预算错误的定位 | 使用下方带 ID 的 curl 示例，将 `max_tokens` 改为 4097，并换一个 ID | HTTP 400，时间线包含 `gateway_rejected`，可读到错误码。相同端点换回合法预算可正常使用 |

在客户端终端准备一次性修改测试，然后从该目录打开 OpenCode：

```bash
workdir=$(mktemp -d)
cd "$workdir"
printf 'def add(a, b):\n    return a - b\n' > calc.py
cat > test_calc.py <<'PY'
import unittest
from calc import add

class AddTest(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)
PY
opencode --model fusion/dsx-fusion --agent build
```

## 出现问题时查哪条日志

每次完整启动都有独立目录。服务器上的 `var/trace/baseline/current` 指向本次运行，包含三项服务的标准输出、物理 worker stderr、Main trace、构建清单以及分进程的 `events-*.jsonl`。服务端的结构化请求事件记录 ID、计数、状态和耗时。调试时可先从最近的公共请求 ID 入手。归档目录保留至手动清理，原始 worker stderr 和测试客户端记录按本机诊断资料管理。

```bash
cd /root/project/mm-infer-poc
source configs/baseline.env.sh
run=$(readlink -f var/trace/baseline/current)
jq -sc 'map(select(.event=="gateway_received")) | sort_by(.ts_s) | .[-5:] | .[] | {public_request_id,attempt_id,endpoint}' "$run"/events-*.jsonl
```

如需可复现地关联某条请求，运行下面的例子。返回头中也能看到 `X-Request-Id` 和 `X-MM-Infer-Attempt-Id`。多人同时使用或公共 ID 重复时，用 attempt ID 查询。

```bash
rid="manual-$(date +%s)-$$"
curl -si http://127.0.0.1:18130/v1/chat/completions \
  -H 'Content-Type: application/json' -H "X-Request-Id: $rid" \
  -d '{"model":"dsx-fusion","messages":[{"role":"user","content":"What is 2+3?"}],"max_tokens":16}'
"$PYTHON_BIN" -m mm_infer.cli.request_log "$rid" --run "$run"
```

- `gateway_received → gateway_routed → engine_received → first_dispatch` 可定位准入、路由和首次调度。`since_received_ms` 使用同机时间戳对齐各进程。事件间隔可能包含模板渲染、进程通信和原生初始化。
- `native_stages` 给出 Main、Base、Domain 各操作的次数、累计和最长耗时（毫秒）。`main.prepare_prefix` 包括首次预填充和后续前缀准备，`main.resident_logits` 是全词表回退。重叠运行的阶段分别计时，累计值可以超过请求墙钟时间。
- Chat 自动工具模式的 `tool_parse` 记录 DSML 参数解析结果、参数个数和耗时。SSE 的 `first_content` 是网关首次观察到文本或工具参数的时间，`first_tool_delta` 表示网关已收到解析后的工具增量。实际工具执行可在 OpenCode 界面核对。取消时查 `transport_cancel`、`cleanup_ack` 或批量的 `child_cleanup_ack`。
- 内网测试配置对所有请求记录 `worker_call_started`、`worker_call_finished` 或 `worker_error`。查询时对照 `worker_pid`、`stage` 和 `stderr_file`。网关的 `gateway_rejected` 可显示提交的输出预算与上限。`stream_terminal` 给出流的终态、SSE 帧数和字节数，即使最初的 HTTP 状态为 200 也应检查它。

在 GPU 服务器回溯某个请求并随时导出整个运行的日志。将 `rid` 设为客户端响应头中的 `X-Request-Id` 或 `X-MM-Infer-Attempt-Id`。

```bash
source configs/baseline.env.sh
run=$(readlink -f var/trace/baseline/current)
"$PYTHON_BIN" -m mm_infer.cli.request_log "$rid" --run "$run" --with-host
"$PYTHON_BIN" -m mm_infer.maintenance.run_archive snapshot \
  --run "$run" "/tmp/fusion-$(basename "$run")-$(date +%s).tar.gz"
```

压缩包权限为 0600，包含导出时归档中已有的服务日志、worker stderr、请求事件、Main 提交记录、启动清单和宿主机采样。导出期间服务可继续写入，各文件的截止时刻可能略有差异。请求事件只记录预算、计数、类型和耗时等诊断字段。客户端工具执行、界面报错和未到达网关的连接错误需在笔记本留存。若 Harness 未显示请求 ID，保存报错原文和带时区的时间即可辅助匹配。通过 SSH 转发时服务端可能只看到回环地址。
