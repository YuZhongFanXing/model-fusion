# 固定 vLLM 补丁与构建输入

当前目标为 mminfer28，固定上游 commit：
`92879e12ba130e12bcc2728939eba86b2644122f`。
`manifest.json` 是应用顺序、patch 哈希、结果源码及兼容二进制哈希的唯一事实源；
结果源码哈希与 `configs/locks/vllm-runtime.json` 交叉校验。

## 有序清单

| 顺序 | 文件 |
|---:|---|
| 1 | `0001-model-registry-subprocess-python.patch` |
| 2 | `0002-scheduler-prefix-cache-metadata.patch` |
| 3 | `0003-engine-phase1-lifecycle-dispatch-hooks.patch` |
| 4 | `0004-worker-phase1-fusion-commit-hooks.patch` |
| 5 | `0005-sampler-resident-logits-hook.patch` |
| 6 | `0006-engine-request-error-isolation.patch` |
| 7 | `0007-scheduler-phase2-request-target.patch` |
| 8 | `0008-engine-final-canonical-commit-hook.patch` |
| 9 | `0009-worker-final-external-token-override.patch` |
| 10 | `0010-speculative-fusion-external-draft.patch` |
| 11 | `0011-preserve-external-ngram-drafts.patch` |
| 12 | `0012-tree-attn-explicit-prefill-classification.patch` |
| 13 | `0013-tree-attn-uniform-batch-cudagraph.patch` |
| 14 | `0014-native-worker-gate-fd.patch` |
| 15 | `0015-external-tree-method.patch` |
| 16 | `0016-external-tree-retained-kv.patch` |
| 17 | `0017-external-tree-native-admission.patch` |
| 18 | `0018-external-tree-fused-canonical-trunk.patch` |
| 19 | `0019-external-tree-exact-graph-sizes.patch` |
| 20 | `0020-external-tree-authoritative-sampling.patch` |
| 21 | `0021-external-tree-compact-native.patch` |
| 22 | `0022-external-tree-zero-trunk.patch` |

这些 patch 定义当前固定 wheel 的 scheduler、dispatch、fusion、commit、terminal、
external tree 和 worker 契约。ABI 名称保留 `MM_INFER_PHASE1_*` 等前缀。
日常项目开发不直接修改 wheel；需要升级注入点时，必须一起更新清单、运行时 lock 和契约测试。

## 校验

从项目根目录运行：

```bash
source configs/baseline.env.sh
"$PYTHON_BIN" -m mm_infer.maintenance.vllm_patch_manifest
"$PYTHON_BIN" -m mm_infer.maintenance.vllm_patch_manifest --print-series
```

重建必须使用固定上游 commit 的独立干净工作树及匹配的二进制输入；按 manifest 顺序应用 patch，
并以 `--patched-tree-root` 检查结果。`scripts/build_vllm_wheel.sh` 和
`scripts/install_vllm_wheel.sh` 是构建／安装入口，不是常规启动步骤。
制品与本机覆盖层的关系见[运行环境说明](../../docs/vllm-environment.md)。
