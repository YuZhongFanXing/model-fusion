"""assigner.py — 语料软分配器（corpus assigner）.

用途：对没有轮到 LLM 展开的 beam，把它的质量按语料统计分配到各个主 token 条目上。
输出是主 token 上的一个分布（和为 1），没有"不知道"的出口。

依赖的现成组件（均已附）
----
* fmgate（revfm/fmgate.cpp，sdsl-lite 之上的 pybind 模块）：倒序语料的 FM-index。本模块只用它的一个方法：
      seg, d, eod, steps = ix.rollout_segment(ctx, min_count, max_depth, start_depth, seed, step0, max_bytes, check_every)
  含义：从 ctx 出发逐字节采样（每个字节：在当前上下文的所有后缀里取最长的、在语料中出现 >= min_count 次的那个，
  按它之后的下一字节出现次数采样一个——实现是读 BWT 区间里一个随机位置的符号，随机数由 hash(seed, 步号) 给出，
  所以整条 rollout 是 (ctx, seed) 的确定函数，与分段方式无关），直到一个"检查点"：完成了一个多字节字符、遇到
  ASCII 非字母数字字节、距上次检查已 check_every 字节、或文档结束。返回采到的字节、最后一次用到的后缀长度 d
  （下一段的 start_depth 提示传 d+1）、是否遇到文档结束、走了几步。没有任何后缀满足时按全语料字节频率采样，
  因此它总有答案——所用后缀可以比 beam 的 pending 字节还短。（next_byte 返回完整直方图、sample_byte 采一个
  字节，供需要它们的场合使用。）
* committer.Committer：first_token(pending, prefix) 判边界处的主 token 是否已唯一；first_token_closed /
  guess(pending, prefix) 给"文本到此结束"时的答案（总有返回）。prefix = cm.pretoken_tail(context)。

算法：固定种子的采样 rollout
----
assign(ix, cm, context, pending, n_samples=10, seed=0)：
    做 n_samples 条 rollout，第 i 条用种子 seed + i。每条从 pending 出发：
      - 调 rollout_segment 在 C++ 里一路采样到下一个检查点；
      - 文档结束 → 结果 = first_token_closed(cur)；
      - 否则在检查点问判定器（判定是单调的：一旦唯一就保持唯一，逐字节检查没有收益），已唯一 → 结果；
      - 走满 max_extra 字节仍未唯一 → 结果 = guess(cur)。
    每条 rollout 给它的结果 1/n_samples 的质量。
成本是线性的：每条 rollout 最多 max_extra 步，每个检查点一次 FFI 调用加一次判定器调用（~50 µs），
与后继字节分布的形状无关；结果是 (输入, seed) 的确定函数。
"""
import sys, random
sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 2)[0])
import fmgate

EOD = 0xFF


def _incomplete_utf8(b: bytes) -> bool:
    for k in range(1, min(4, len(b) + 1)):
        c = b[-k]
        if c < 0x80:
            return False
        if c >= 0xC0:
            need = 2 if c < 0xE0 else 3 if c < 0xF0 else 4
            return k < need
    return False


def _global_first_token_distribution(ix, cm, prefix: bytes):
    """Map the corpus unigram byte histogram to a complete first-token fallback.

    A truncated corpus document can end while ``pending`` is empty.  There is
    then no token for ``first_token_closed`` to return.  The public assigner
    contract nevertheless has no "unknown" result, so use the same index's
    global next-byte distribution instead of returning an empty mapping.
    """
    _, _, histogram = ix.next_byte(b"", 1, 0, 0)
    out = {}
    for byte, count in histogram.items():
        byte = int(byte)
        if byte in (0x01, EOD) or count <= 0:
            continue
        token = cm.first_token_closed(bytes((byte,)), prefix)
        if token is None:
            token = cm.first_token_closed(bytes((byte,)), b"")
        if token is not None:
            out[token] = out.get(token, 0.0) + float(count)
    total = sum(out.values())
    if not out or total <= 0.0:
        raise RuntimeError("assigner global byte fallback produced no main token")
    return {token: mass / total for token, mass in out.items()}


def assign(ix, cm, context: bytes, pending: bytes, n_samples=10, seed=0, min_count=20, max_ctx=64, max_extra=24, check_every=16):
    prefix = cm.pretoken_tail(context)
    out = {}
    for i in range(n_samples):
        cur, hint, step, t = pending, 0, 0, None
        while step < max_extra:
            seg, d, eod, steps = ix.rollout_segment(context + cur, min_count, max_ctx, hint, seed + i, step, max_extra - step, check_every)
            cur += seg; hint = d + 1; step += steps
            if eod:
                t = cm.first_token_closed(cur, prefix)
                break
            if _incomplete_utf8(cur):
                continue
            t = cm.first_token(cur, prefix)              # one committer call per check point
            if t is not None:
                break
        if t is None:
            t = cm.guess(cur, prefix)
        if t is not None:
            out[t] = out.get(t, 0.0) + 1.0 / n_samples
    z = sum(out.values())
    if not out or z <= 0.0:
        return _global_first_token_distribution(ix, cm, prefix)
    return {k: v / z for k, v in out.items()}


if __name__ == "__main__":
    import time, statistics
    from committer import Committer
    cm = Committer("deepseek-ai/DeepSeek-V4-Flash")
    ix = fmgate.open(fmgate, sys.argv[1] if len(sys.argv) > 1 else "data/corpus_g_rrr15.fm")
    cases = [(b"The results of the study showed that the", b" pat"), (b"import numpy as np\nimport pandas as", b" p"),
             (b"Somatic mutations in", b" TP"), (b"mutations in", b" BR"), ("多模型协同推理框架的核心思".encode(), "路".encode()),
             (b"def compute_total(values):\n    return", b" su"), (b"The quick brown", b" fo"), (b"mutations in", b" KRAS")]
    ts = []
    for ctx, pend in cases:
        t0 = time.perf_counter(); p = assign(ix, cm, ctx, pend); dt = (time.perf_counter() - t0) * 1e3; ts.append(dt)
        top = sorted(p.items(), key=lambda kv: -kv[1])[:3]
        print(f"{pend!r:10} {dt:6.1f} ms | top {[(cm.id_bytes[t], round(v, 2)) for t, v in top]}")
    print(f"median {statistics.median(ts):.1f} ms, max {max(ts):.1f} ms")
