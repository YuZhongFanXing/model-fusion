# 验证入口

本目录的脚本要求显式调用，不参与默认 unittest discovery。当前已通过的 GPU 范围和测量值
见 [基线说明](../../docs/implementation-summary.md)。始终从项目根目录运行：

```bash
source configs/baseline.env.sh
```

## 当前基线复现

按根目录 README 启动并修正 DSX CPU affinity 后，验证 API 并执行两轮固定吞吐测试：

```bash
"$PYTHON_BIN" tests/validation/validate_baseline.py \
  --output-dir var/results/gateway-check
```

检查 health、models、JSON 16 tokens、SSE 16/128 tokens、输出一致性；随后每轮
1×64 预热 + 10×64 正式生成。`--api-only` 跳过测速；`--url`、`--model` 可显式指定目标。
输出目录必须不存在，避免覆盖已有证据。HTTP 成功本身不替代 trace 账本和 native 融合检查。

停止该 HTTP 栈，再单独运行原生双请求检查，避免重复加载三份模型：

```bash
bash scripts/stop.sh
"$PYTHON_BIN" tests/validation/validate_native_baseline.py \
  --output-dir var/results/native-check
```

此入口加载同一组模型，自动应用 CPU affinity helper，执行两个 prompt × 两轮 × 8 tokens；
验证重复 token 一致、非空差分步骤、4/4 open/terminal 和 worker 请求表清空。
默认读取 `configs/local.yaml` 的 execution/tokenizer 配置，可用 `--config` 选择其他完整 manifest。
启动前用 `mm_infer.cli.start_plan --format json` 保存实际配置、静态能力及词表对齐报告。
服务退出后应检查 `nvidia-smi`，只核对本次资源变化，不清空其他服务。

原始基线证据保存在 `var/results/baseline/`；新实验不得覆盖该目录。配置、环境、硬件、
worker 版本及资源采样必须与新结果一起保存。当前吞吐是单并发 HTTP/SSE 端到端速率。

## 回归测试与制品检查

```bash
source configs/baseline.env.sh
env -i HOME="$HOME" PATH="$PATH" PYTHONHOME="$PYTHONHOME" PYTHONPATH="$PYTHONPATH" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$PYTHON_BIN" -m unittest discover -s tests -p 'test_*.py' -v
"$PYTHON_BIN" -m mm_infer.maintenance.proto_codegen --check
"$PYTHON_BIN" -m mm_infer.maintenance.vllm_patch_manifest
```

部署 flags 与回归输入分离，解释器和依赖覆盖层保持一致。测试中的 `configs` 夹具不用于启动。
协议或 trace 行为用正式 unittest 覆盖，不用临时打印替代断言。

## 专项验证工具

以下是代码能力的专项检查入口，不表示相应能力已在当前 native 基线上通过：

| 入口 | 范围 |
|---|---|
| `validate_openai_features.py` | stop、结构化输出、tool call、流取消与恢复 |
| `validate_cache_routes.py` | prefix cache、salt、路由与错误响应 |
| `validate_subquery_rollover.py` | Domain view 连续 rollover，需要专门配置与 GPU |
| `validate_speculative_rejection.py` | CUDA rejection sampler，不加载完整模型 |
| `run_benchmark.py`、`run_soak.py` | 可配置并发、trace 关联与压力测量 |
| `run_human_eval.py`、`data/` | 人工质量评测工具及固定题集 |
| `smoke_request.sh` | 通用 Gateway 连通性工具，需传入当前端口和模型 |

专项工具可能采用合成或 dual-vLLM 配置；运行前使用 `--help` 明确参数、模型和验证边界。
不得把专项配置下的结果直接归入当前 DSX 基线。

## Agent API 与长窗

排查失败用例时，先留存本次测试目录、公共请求 ID、协议、HTTP 状态和响应体 ID（若已返回）。
Main 冷启动会清空当前 trace，请在重启前提取该请求的事件。已完成请求的离线查询命令、
批量断连的证据边界和各环节的日志字段见[测试日志与故障回溯设计](../../docs/project-technical-document.md#测试日志与故障回溯设计)。

按 README 启动当前维护配置、完成 affinity 后，按顺序运行，结果目录使用新名称：

```bash
"$PYTHON_BIN" tests/validation/validate_agent_contract.py --output var/results/agent-contract
"$PYTHON_BIN" tests/validation/validate_context_windows.py --config configs/local.yaml --output var/results/context-windows
"$PYTHON_BIN" tests/validation/validate_cancellation.py --iterations 100 --output var/results/cancellation
"$PYTHON_BIN" tests/validation/validate_cancellation.py --queued-isolation --output var/results/cancellation-isolation
"$PYTHON_BIN" tests/validation/validate_cancellation.py --batch-disconnect --output var/results/cancellation-batch
"$PYTHON_BIN" tests/validation/validate_agent_clients.py --clients codex claude opencode --output var/results/agent-clients
"$PYTHON_BIN" scripts/benchmark_gateway_contract.py --model dsx-fusion --runs 10 --warmup 1 --tokens 64 --output var/results/agent-benchmark.json
"$PYTHON_BIN" -m mm_infer.maintenance.dsx_build --check
```

256000 容量探针可能需要数分钟，使用维护配置的 1800 秒 deadline。它使用重复 token，不衡量检索质量。
客户端测试在独立临时工作目录执行工具，会记录工具结果并独立运行 unittest；不要与性能测试并行。
断连用例只关闭生成连接，并使用 GET 查询状态。批量用例在第一个 prompt 开始输出时断开，
等待整组确认。取消耗时见 summary 的 p95/max。
