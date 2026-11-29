# 运行与维护入口

在项目根目录先执行 `source configs/baseline.env.sh`。启动过程及 CPU affinity 命令见根目录 README。

| 入口 | 用途 |
|---|---|
| `start.sh --dry-run` / `--check` | 展示最终启动配置／环境预检，不加载整套模型 |
| `start.sh` / `status.sh` / `stop.sh` | 启停并查看当前 manifest 的进程、端口和 worker |
| `benchmark_gateway_contract.py` | 已运行 Gateway 的固定单并发 HTTP/SSE 吞吐测试 |
| `smoke_vllm_dsx_main.sh` | 原生 DSX＋llama 三模型验证；推荐通过 `validate_native_baseline.py` 运行以应用绑核 |
| `smoke_vllm_llama_native.py` | 原生请求重复一致性、融合统计与终态清理 |
| `validate_llama_cpp_native_tree.py` | llama.cpp 树状态正确性诊断 |
| `build_llama_cpp_native.sh` | 本地源码重建 llama.cpp worker，需匹配编译器及动态库 |
| `build_phase3_extensions.py` | 为当前 Python ABI 重建 fastcommit/fmgate |
| `build_phase3_assigner_corpus.py` | FM 语料/索引准备工具；修改索引后需重新验证 |
| `generate_domain_data_plane_pb2.py` | 协议生成包装入口 |
| `install_vllm_wheel.sh` / `build_vllm_wheel.sh` | 按固定 lock 安装或重建制品；不是常规启动步骤 |
| `regenerate_vllm_runtime_lock.py` | 明确升级制品时更新 lock |
| `check_gpu.sh` | CUDA 环境探测；可用 `PYTHON="$PYTHON_BIN"` 选择当前解释器 |

生命周期脚本通过 `process_registry` 校验进程身份和 manifest，使用 runtime 锁和 pidfd。
默认 stop 只处理登记的进程组，保留共享服务器上的其他服务；不应开启全项目进程扫描来替代正常停止。
新测试结果写入独立的 `var/results/` 子目录；完整命令见 `tests/validation/README.md`。
