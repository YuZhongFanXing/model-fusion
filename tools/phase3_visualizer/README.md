# Converter trace 可视化

该工具读取 `phase3.visualization.v1` 实际采集数据，展示所选 request、determination 和 round
的 converter beam、概率质量、分配和 canonical commit。它是只读 trace 查看器，不加载模型。

在启动推理前设置：

```bash
export MM_INFER_PHASE3_VISUALIZATION_TRACE_PATH="$PWD/var/trace/baseline/visualization.jsonl"
```

启停命令和运行环境见根目录 README。该采集会增加 CPU/文件开销，结果必须标明启用了可视化。
读取一份已经生成的 trace：

```bash
PYTHONPATH=src bash tools/phase3_visualizer/start.sh var/trace/baseline/visualization.jsonl
```

默认前台监听 `http://127.0.0.1:8787`，Ctrl-C 停止。可设置
`PHASE3_VISUALIZER_HOST`、`PHASE3_VISUALIZER_PORT`。API 提供 `/api/health`、
`/api/requests`、`/api/request/<request_id>`。显示仅来自显式选中的实际请求，缺失数据返回错误；
未采集的 Main 概率不会用 Base/Domain 概率代替。
