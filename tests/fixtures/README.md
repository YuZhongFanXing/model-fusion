# 回归测试夹具

`configs/` 中的 manifest 是 config loader、路由、协议、tokenizer guardrail 和 runner factory
测试输入，覆盖同 tokenizer、跨 tokenizer 和远程注册场景。模型名与资源尺寸用于触发断言，
不表示模型已部署或这些配置已通过当前 GPU 验收。

当前唯一运行配置在 `configs/local.yaml`，本目录不能作为启动配置列表。

`tokenizer/` 是本地两词 WordLevel tokenizer，供 CLI 的 omission marker 编码测试使用，
不加载真实模型，也不依赖另一个服务器的路径。
