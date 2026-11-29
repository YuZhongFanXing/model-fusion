# 跨 tokenizer 算法与离线校验组件

本包包含共享 beam、概率质量账本、deterministic union、byte/token stream、converter、
canonical commit/re-root 和模型适配器。部分组件被当前 Domain runner 直接复用；
本目录不是可删除的测试结果。

`LookupModel`、`ClosedPrefixCommitter`、`DeterministicAssigner` 是确定性测试适配器。
真实路径使用 fastcommit、FM assigner、tokenizer 和 native tree rounds。
正式测试位于 `tests/unit/phase3/`，整栈验收位于 `tests/validation/`。

需要重建 C++ 扩展时，从项目根目录执行：

```bash
source configs/baseline.env.sh
"$PYTHON_BIN" scripts/build_phase3_extensions.py
```

源码、SDSL 和 Python ABI 必须与当前环境匹配。总体计算路径见
[架构文档](../../../docs/project-technical-document.md)。
