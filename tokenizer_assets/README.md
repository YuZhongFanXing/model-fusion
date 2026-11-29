# Tokenizer 运行资产

该目录保存跨 tokenizer 推理直接加载的源码、编译扩展和 FM 索引。

- `phase3_scripts/committer.py`、`fastcommit.cpp`：规范字节/token 提交。
- `phase3_scripts/revfm/assigner.py`、`fmgate.cpp`：概率质量软分配和 FM 索引访问。
- `phase3_assigner_corpus/`：当前语料、FM 索引及其 manifest。

Python 编译扩展由本地环境提供，不纳入 Git。构建入口是项目根目录的
`scripts/build_phase3_extensions.py`，依赖 `models/build-inputs/sdsl-lite/inst`。
修改索引或算法会影响融合输出，需要重新做正确性和 GPU 基线验证。
