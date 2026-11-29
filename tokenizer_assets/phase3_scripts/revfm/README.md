# revfm — 倒序语料 FM-index（语料软分配器的底层索引）

`fmgate.cpp` 是 sdsl-lite 之上的 pybind11 模块：对**倒序**后的语料建 FM-index，只保存 BWT 的
Huffman 小波树与 256 项 C 数组（不存后缀数组采样，不支持 locate）。用途只有一个：给定任意左上下文，
返回其后下一个字节的完整直方图。

## 构建

```bash
source configs/baseline.env.sh
"$PYTHON_BIN" scripts/build_phase3_extensions.py --component fmgate
```

从项目根目录运行，SDSL 输入位于 `models/build-inputs/sdsl-lite/inst`。

语料格式：原始字节流；文档之间用 `\xff` 分隔（永远不是合法 UTF-8）；NUL 会被映射为 0x01。
索引类按位向量类型分：`Plain`（约 1.07× 语料体积，最快）、`Rrr15`（约 0.41×，默认推荐）、
`Rrr63` / `Rrr127`（约 0.27×，更慢）。`fmgate.open(fmgate, path)` 按文件名后缀（`_rrr15.fm` 等）选类。
索引须常驻内存使用。

当截断语料恰好在空 `pending` 处命中文档结束符时，结束态本身没有可映射的 Main token。
`assigner.py` 此时把同一索引的全局下一字节直方图映射到 Main 首 token，作为确定性的完整
分布 fallback；不会返回空分布，也不会把 EOD/NUL sentinel 当作文本字节。

## 接口（调用方只需要这一个）

```
d, n, hist = ix.next_byte(ctx: bytes, min_count: int, max_depth: int)
```

在 `ctx` 的所有后缀中取**最长且在语料中出现 >= min_count 次**的后缀（长度 `d`，出现 `n` 次），返回其后
的下一字节直方图 `hist = {byte: count}`。没有任何后缀满足时 `d = 0`，返回全语料字节直方图——所以它
总有答案，所用后缀可以短于调用方关心的字节串。底层原语 `search` / `extend` / `hist` 也导出，
`assigner.py` 不需要它们。

## 文件

- `fmgate.cpp` — 索引模块；构建使用上文的项目统一入口。
- `assigner.py` — 语料软分配器：把一条 beam 的质量按语料统计分配到主 token 条目上（用 `next_byte`
  与 `../committer.py`）。
- `../../phase3_assigner_corpus/` — 当前索引、语料与 manifest。
