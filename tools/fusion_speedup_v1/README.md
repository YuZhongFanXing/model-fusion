# 可选 worker 探针支持代码

该目录提供 `mm_infer.cli.phase3_vllm_backend_probe` 的 opt-in Python overlay 及其辅助代码。
它不在当前 DSX/llama.cpp 部署路径中，默认启动不会将该目录放入 `PYTHONPATH`。
保留这些文件用于现有 worker 探针和回归测试的显式依赖；当前推理架构及启动入口见根目录 README。
