# Wire 协议源文件

`control_plane.proto` 与 `domain_data_plane.proto` 定义协同推理的 gRPC wire 协议。
对应的 Python 生成代码已提交至 `src/mm_infer/grpc/generated/`，仅由正式运行时代码导入。

Domain data plane 只支持 protocol v3。`OpenRequest` 携带 Domain PromptView 与 descriptor；
`AdvanceBatch` 按 Domain 聚合同一 Main scheduler forward 的 request entry，并表达 canonical
commit、下一 `RequestTarget`、取消和终态。Domain Base/Model 分别通过 `EngineProgress` 上报
prefill/cache 进度，Main 不下发物理 cache 指令。

step、diff 和终态同时校验 request、view、canonical index、step 与 dispatch identity；旧 revision、
旧 progress epoch 和迟到 dispatch 不能改变当前请求状态。协同失败必须隔离到请求级。

生成文件是可复现的构建产物，不应手工修改。`requirements.txt` 锁定了
`grpcio-tools`；当前加载的工具链还须与隔离环境匹配。维护命令还会自动把 protoc 生成的顶层 import 转换为包内相对 import：

```bash
# 修改 .proto 后重新生成四个 Python 文件
source configs/baseline.env.sh
"$PYTHON_BIN" -m mm_infer.maintenance.proto_codegen

# 在 CI/提交前只检查是否漂移，不改写工作树
"$PYTHON_BIN" -m mm_infer.maintenance.proto_codegen --check
```

环境脚本提供包含 `src` 与依赖覆盖层的 `PYTHONPATH`。修改协议时，先在
`.proto` 中保留已删除的 field number/name（`reserved`），再生成并提交四个运行时模块，最后
运行协议定向测试和完整 `unittest` 回归。不得复用已发布的 field number，也不得只更新
`.proto` 而遗漏生成文件。
