# 本地运行环境与制品

## 运行组成

当前基线需要项目源码、三份 GGUF、两个 tokenizer/metadata 目录、DSX worker、llama.cpp worker、
fastcommit/fmgate 扩展、FM 索引以及固定 mminfer28 Python 运行环境。
模型权重和运行二进制未纳入 Git；仅 clone 代码不会自动获得一个可运行环境。

| 路径 | 内容 |
|---|---|
| `models/DeepSeek-V4.1-Flash-1017-dsx-t16/` | Main GGUF 与 expert-rank |
| `models/llama-quantized/` | Qwen3.5 Base/Domain GGUF |
| `models/model/DeepSeek-V4.1-Flash/`、`models/model/Qwen3.5-9B/` | tokenizer 与 metadata |
| `models/dsx/`、`models/llama.cpp/` | 当前 native worker 的源码及构建输入 |
| `models/build-inputs/` | SDSL 与 CUDA 构建依赖 |
| `models/baseline-artifacts/` | 模型／制品哈希、源码修改快照及路径清单 |
| `var/runtime/dsx-validation/bin/` | 隔离 Python、console entrypoint 和 worker 动态库包装器 |
| `var/runtime/dsx-site-packages/` | 固定 mminfer28 与所需包的覆盖层 |
| `var/lib/server182/`、`var/lib/cuda-12.4/` | 本机 worker 所需的兼容动态库 |
| `var/bin/llama-native-worker` | llama.cpp 原生 worker |
| `.venv/`、`.cache/uv/python/` | 公用依赖与基础 Python 安装，隔离环境仍依赖它们 |

目录中的 `server182`、`dsx-validation` 是当前包装器绑定的制品路径，不能只因名字像测试目录而删除。
三份 GGUF 合计约 249.9 GiB，校验信息位于 `models/baseline-artifacts/`。

## Python 与 vLLM

```bash
source configs/baseline.env.sh
"$PYTHON_BIN" -c 'import vllm; print(vllm.__version__)'
"$PYTHON_BIN" -m mm_infer.maintenance.proto_codegen --check
"$PYTHON_BIN" -m mm_infer.maintenance.vllm_patch_manifest
```

目标 vLLM 为 `0.20.1rc1.dev50+g92879e12b.mminfer28`，CPython 3.12。
`configs/locks/vllm-runtime.json` 固定制品版本与安装文件哈希，`patches/vllm/manifest.json`
是补丁顺序／哈希来源。不要直接修改固定 wheel 或生成的 protobuf。

本机系统 glibc 为 2.31；隔离 loader 使用兼容的 glibc 2.35 和 libstdc++。
环境脚本设置 `PYTHONHOME`、包含 `src` 的 `PYTHONPATH` 及所需路径。
实际模型、引擎、worker 包装器、tokenizer、GPU 和容量在 `configs/local.yaml` 的 execution/native
部分配置；启动入口将其转换为固定 wheel 的环境 ABI。不要再通过旧模型环境变量覆盖显式 manifest。
直接使用系统 Python 或裸 `.venv/bin/python` 不能代表当前 mminfer28 验收环境。
跨机器迁移时必须重新准备解释器、动态 loader 和包装器，不能仅改 YAML 中的模型路径。

## GPU 与 CPU 前置条件

两张 A100 80GB、MIG 关闭，CUDA 驱动和 `/dev/nvidia-uvm` 必须可访问。
`nvidia-smi` 正常不足以证明 CUDA 能初始化。当前本机权限已通过模型加载验证。

DSX 启动后，需要将 `cpu-experts` 放在 CPU16，`cpu-exp-0..13` 放在 CPU0..13；Main 保持 CPU14。
当前二进制的线程 affinity 会继承父线程的单核限制，必须使用部署级 helper 修正：

```bash
"$PYTHON_BIN" -m mm_infer.maintenance.dsx_affinity \
  --parent "$(cat var/run/baseline/main.pid)" \
  --binary var/build/dsx-agent/target/release/main-forward-worker --output var/run/baseline-affinity.json
```

服务就绪后，以当前 manifest 注册的 Main PID 为父进程执行，完整命令见 README。
`start.sh` 的短生命周期进程不一定保留后台服务的父子关系，不能据此可靠发现 DSX。
helper 只检查指定进程的后代及精确匹配的 DSX 可执行文件，等待专家线程建立后应用一次修正；
已经确认属于该父进程的 worker 会继续跟踪，并检查进程存活/创建时间，防止 PID 被复用。
当前放置方案要求 CPU0–16 可用；换硬件需重新制定 CPU 分配和验证。

## 构建与更新

常规启动复用已验证的二进制。重建扩展可使用 `scripts/build_phase3_extensions.py`；
llama worker 使用 `scripts/build_llama_cpp_native.sh`，SDSL 输入位于
`models/build-inputs/sdsl-lite/inst`。DSX/llama.cpp 的本地源码修改也是构建输入，不能只按
上游 Git commit 重建后就宣称得到相同二进制。新编译器、CUDA 或模型产物均需重新验收。

本机没有把覆盖层目录冒充可发布的 wheel。完整 wheel 的预期身份保留在 lock 中，
安装／构建入口需另行具备对应制品和外部构建输入。

## 当前 DSX 取消补丁与 tokenizer

当前执行文件为 `var/build/dsx-agent/target/release/main-forward-worker`，由
`var/runtime/dsx-validation/bin/dsx-agent-worker` 包装。原始 `models/dsx/` 保留为构建输入，
项目修改由 `patches/dsx/manifest.json` 固定基础文件和补丁哈希；不直接改导入的 worker。

```bash
source configs/baseline.env.sh
"$PYTHON_BIN" -m mm_infer.maintenance.dsx_build
"$PYTHON_BIN" -m mm_infer.maintenance.dsx_build --check
```

构建使用隔离源目录、`cargo --locked`、CUDA 12.6、SM80；本机 Rust 为 1.100.0。
`.cache/cargo` 与 `.cache/rustup` 为本地工具链。构建入口生成动态 loader 包装器，
记录 `var/build/dsx-agent/build-identity.json`；修改补丁、编译器或源码后重新验收。
取消在预填充 chunk/layer 边界及 Engram 收集线程中检查，请求清理等待在途工作完成。

Main tokenizer 来自 `deepseek-ai/DeepSeek-V4.1-Flash`，revision
`314113f8a7dadb388215396ba5fbee2c610a04d6`，下载文件哈希见
`configs/locks/deepseek-v41-tokenizer.json`。其全部 129280 个 token IDs 与 GGUF 精确一致。
模板来自同一模型仓库，项目副本默认关闭 thinking，并将 developer 角色渲染为 System；
许可证保留在 `configs/templates/deepseek-LICENSE`。parser 为项目插件，无需改固定 vLLM wheel。
