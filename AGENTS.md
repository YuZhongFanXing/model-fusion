# Repository Guidelines

## Current baseline

- DSX Main: DeepSeek-V4.1-Flash-1017-dsx-t16 GGUF.
- llama.cpp Base/Domain: Qwen3.5-9B Base-grease-v2 and Domain-grease-v2 Q4_K_M GGUF.
- vLLM mminfer28 controls scheduling; Gateway exposes OpenAI-compatible JSON/SSE.
- Native Domain coordination is in-process; physical workers own their model/KV state.
- Hardware: two A100 80GB GPUs, MIG disabled. DSX uses GPU0 and auxiliary experts on GPU1;
  Base and Domain share GPU1. Do not apply dual-vLLM percentage budgets to DSX placement.
- Public total context is 256000 Main tokens. Physical DSX context is 262144 (chunk 4096). The latest GPU run used 8192 auxiliary tokens per worker. The next deployment configures 16384 per worker and a 3072 Main-token logical view.
  Public model is `dsx-fusion`. Capacity and small real-client tool tasks have GPU evidence;
  cancellation cleanup is confirmed, but prefill cleanup is about 8 seconds and misses the 5-second target.
  Broader client workflows and projected-window shrink remain unaccepted; see implementation-summary.md.

## Commands

Run from the repository root in bash:

```bash
source configs/baseline.env.sh
bash scripts/start.sh --dry-run
bash scripts/start.sh --check
```

Follow README for full startup: the patched DSX worker requires the one-shot
`mm_infer.maintenance.dsx_affinity` helper during startup with
`--binary var/build/dsx-agent/target/release/main-forward-worker`. It binds expert threads to CPUs 0–13,
coordinator to CPU16, and leaves Main on CPU14. Check conflicts before loading models.
Use `bash scripts/status.sh` and `bash scripts/stop.sh` for this manifest only.
Never stop unrelated GPU workloads to make a test pass.

For regression tests, use the isolated interpreter and dependencies, with deployment flags removed:

```bash
source configs/baseline.env.sh
env -i HOME="$HOME" PATH="$PATH" PYTHONHOME="$PYTHONHOME" PYTHONPATH="$PYTHONPATH" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$PYTHON_BIN" -m unittest discover -s tests -p 'test_*.py' -v
"$PYTHON_BIN" -m mm_infer.maintenance.proto_codegen --check
"$PYTHON_BIN" -m mm_infer.maintenance.vllm_patch_manifest
```

**Critical**: Python scripts/tests must have `src` in `PYTHONPATH`. The baseline environment supplies
`src` plus the fixed package overlay. Do not replace that entire path with `src` when using this runtime.
Installed console commands do not need a separate `PYTHONPATH=src` prefix.

## Configuration and files

- `configs/local.yaml` + `configs/baseline.env.sh` are the maintained deployment inputs.
- Manifest precedence: `--config`, `CONFIG`, `MM_INFER_CONFIG`, default `configs/local.yaml`.
- Config is strict version 4 with `common`, `main`, `domain` sections; no includes or inherited fragments.
- Config dataclasses use `freeze_dataclass_containers()` for deep immutability.
- `tests/fixtures/configs/` is test input, not a deployment catalogue.
- Secrets remain environment-only and must not enter documentation, code or results.
- `models/`, `var/runtime/`, `var/lib/`, `var/bin/`, `.venv/` and `.cache/uv/python/` contain required
  local model/build/runtime assets. They are not disposable test output.
- Current measured evidence is `var/results/baseline/`. New experiments use new output directories.
- Runtime state and traces go to `var/run/baseline/` and `var/trace/baseline/`.

| Port | Role |
|---|---|
| 18130 | Gateway |
| 18132 | Main vLLM |
| 19390 | ControlPlane |
| 19301 | Domain registration metadata; native mode does not launch a separate gRPC listener |

## Development and validation

Use Python 3.11+, four spaces, snake_case, ASCII by default. Use English ASCII directory names. Reusable implementation belongs under
`src/mm_infer/`. Preserve the fixed wheel ABI names (`MM_INFER_PHASE1_*` etc.). Do not edit the wheel
or generated protobuf manually. Regenerate protocol modules with `mm-infer-generate-proto` and run
its `--check` mode after relevant changes. `patches/vllm/manifest.json` owns patch order/hashes;
`configs/locks/vllm-runtime.json` owns runtime identity.

The maintained regression framework is unittest, with tests in `tests/unit/`, `integration/`, `contract/`.
Do not remove active regression coverage because its test name contains a phase number. GPU/full-stack
checks live in `tests/validation/` and are excluded from default discovery. Native sparse generic
`fusion_count`/work accounting are incomplete; use native counters plus canonical commit evidence.

Keep durable architecture in `docs/project-technical-document.md`, API behavior in
`docs/openai-api-reference.md`, measured baseline and validation limits in `docs/implementation-summary.md`,
and runtime requirements in `docs/vllm-environment.md`. Update these documents rather than adding stage
plans, development diaries, migration histories or duplicate result summaries.

## Inference Layer Boundary

This section is the authoritative inference-layer boundary for all agent changes.
The original standalone principles note was removed; the principles below remain mandatory.

The inference layer executes model requests under explicit model resource and capability constraints. It
may tokenize inputs, enforce context limits, reserve output budgets, truncate inputs deterministically,
validate model parameters, route and schedule inference, manage KV cache, and stream model outputs.

The inference layer must not interpret conversation semantics or take over Agent/Context responsibilities.
In particular, it must not:

- summarize or semantically prune conversation history;
- decide which messages are important;
- retrieve long-term memory or manage conversation state;
- perform agent planning or tool orchestration;
- ask another LLM to rewrite context.

Features requiring those behaviors belong in the Agent/Context layer. Keep inference transformations
model-bounded, deterministic, explicit in configuration/protocol, and testable without semantic judgment.
