r"""committer.py — 首主 token 判定器（main-tokenizer first-token committer）.

接口
----
    cm = Committer("deepseek-ai/DeepSeek-V4-Flash")      # 主侧 tokenizer（byte-level BPE）
    cm.first_token(pending: bytes, prefix: bytes = b"") -> int | None
        pending = 某条 beam 自上一个已提交主 token 边界以来的字节串。
        prefix  = 已提交历史末尾那个可能仍在继续的 pretoken 的字节（cm.pretoken_tail(history) 算出）。
                  它让判定器能复现上下文中的规范切分并定位边界；已提交的主 token 停在字符中间、或停在
                  跨字符簇 token 之后（泰文/缅文/泰米尔文等）时必不可少。
        返回：主 token id —— 对 pending 的任何字节延续，主 tokenizer 在该边界处切出的 token 都是它；
              None     —— 尚不唯一（需要更多字节）。
        性质：可靠（绝不把不唯一的情况报成唯一）；精确（唯一时一定给出）；是 tokenizer 的纯函数，无状态。
    cm.first_token_closed(pending, prefix=b"") -> int
        假定文本在 pending 之后结束时该边界处的 token；总有返回值。
    cm.guess(pending, prefix=b"") -> int
        同上，用于"必须给个答案"的场合（语料分配器的深度上限处）。
    cm.pretoken_tail(history: bytes) -> bytes
        history 末尾那个可能仍在继续的 pretoken 的字节（含未完成字符的字节），作为 prefix 传入。

判定逻辑（三步，前两步是快路径，第三步给出完整答案；均作用于边界之后的字节 r = pending，
prefix 只用于解码与定位边界）
----
1. 含边界的 pretoken 已闭合：非空白 pretoken 只要其后已出现下一个 pretoken 即闭合；空白 pretoken 要等到其后
   出现非空白字符（正则 \s*[\r\n]+ 会把 "\n"+空格+"\n" 重新并成一个 pretoken）。BPE 不跨 pretoken 边界，
   encode 即精确答案。
2. 首 pretoken 开放时的跨越检查：设 encode(pending) 的首 token 边界在字节 c；若词表中不存在任何
   token 能与已知字节相容地跨越 c（超出 pending 的部分视为任意延续），则没有任何 merge 能跨越 c，
   首 token 已定。（充分条件，可能漏判。）
3. merge 模拟：对开放 pretoken 做分支搜索——状态 = 覆盖已知字节的 piece 序列；转移 = pretoken
   在此结束 / 已知 piece 间按 rank 触发最小 rank merge / 末尾 piece 与未知延续按 merge 表跨界合并。
   收集所有可达的首 piece；集合为单例即判定。
"""
import bisect, hashlib, json, os, pickle, tempfile, unicodedata
from functools import lru_cache
from transformers import AutoTokenizer


def _byte_tables():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    enc = {b: chr(c) for b, c in zip(bs, cs)}
    dec = {chr(c): b for b, c in zip(bs, cs)}
    return enc, dec


class Committer:

    def __init__(self, tokenizer_name, fast=True):
        self.tok = AutoTokenizer.from_pretrained(tokenizer_name, split_special_tokens=True)   # 文本里的特殊 token 字面量按普通字节处理
        self.ENC, self.DEC = _byte_tables()
        vocab = self.tok.get_vocab()
        added = set(self.tok.get_added_vocab().values())   # 特殊/添加 token：编码器不会从文本产生它们，排除在字节模型之外
        self.special_ids = added
        self.id_bytes = {}
        for t, i in vocab.items():
            if i in added:
                continue
            try:
                self.id_bytes[i] = bytes(self.DEC[ch] for ch in t)
            except KeyError:
                pass
        self.bytes_id = {b: i for i, b in self.id_bytes.items()}
        self.TOKS = sorted(self.id_bytes.values())
        self.TOKSET = set(self.TOKS)
        self.LMAX = max(len(t) for t in self.TOKS)
        self.PT = self.tok.backend_tokenizer.pre_tokenizer
        backend = json.loads(self.tok.backend_tokenizer.to_str())
        nz = backend.get("normalizer")
        self.has_normalizer = bool(nz) and bool(nz.get("normalizers", [nz]))   # 例如 Qwen 的 NFC：会改写字节，破坏字节偏移对应
        # Parsing the Qwen merge table is pure preprocessing but can take
        # minutes at every service start. Cache only this derived table, keyed
        # by the tokenizer JSON identity; all token bytes and decision logic
        # are still rebuilt from the live tokenizer above.
        self.RANK, self.LEFT = self._load_merge_table(backend["model"]["merges"], tokenizer_name)
        self._det_bpe = lru_cache(maxsize=1 << 18)(self._det_bpe_impl)
        self._selfd = lru_cache(maxsize=1 << 16)(self._selfd_impl)
        # 可选的 C++ 核心（fastcommit.cpp，同目录 build_fastcommit.sh 构建）：接口不变，只替换跨越检查与 merge 模拟
        self.core = None
        if fast:
            try:
                import fastcommit
                toks = [b"" for _ in range(max(vocab.values()) + 1)]
                for i, b in self.id_bytes.items():
                    toks[i] = b
                merges = []
                for (a, b), r in sorted(self.RANK.items(), key=lambda kv: kv[1]):
                    ia, ib, ir = vocab.get(a), vocab.get(b), vocab.get(a + b)
                    if ia is not None and ib is not None and ir is not None:
                        merges.append((ia, ib, ir))
                self.core = fastcommit.Core(toks, merges)
                self.byte_id = [vocab[self.ENC[b]] for b in range(256)]
            except ImportError:
                self.core = None

    @staticmethod
    def _load_merge_table(merges, tokenizer_name):
        cache_root = os.environ.get("MM_INFER_PHASE3_COMMITTER_CACHE_DIR",
                                    "/tmp/mm-infer-committer-cache")
        try:
            tok_file = os.path.join(str(tokenizer_name), "tokenizer.json")
            stat = os.stat(tok_file)
            identity = f"{os.path.realpath(tok_file)}:{stat.st_size}:{stat.st_mtime_ns}:{len(merges)}"
            key = hashlib.sha256(identity.encode()).hexdigest()[:32]
            cache_path = os.path.join(cache_root, key + ".pickle")
            with open(cache_path, "rb") as stream:
                cached = pickle.load(stream)
            if cached.get("identity") == identity:
                return cached["rank"], cached["left"]
        except (OSError, EOFError, KeyError, ValueError, pickle.PickleError):
            cache_path = None

        rank, left = {}, {}
        for r, m in enumerate(merges):
            a, b = (m if isinstance(m, list) else m.split(" ", 1))
            rank[(a, b)] = r
            left.setdefault(a, []).append((b, a + b))
        if cache_path is None:
            try:
                tok_file = os.path.join(str(tokenizer_name), "tokenizer.json")
                stat = os.stat(tok_file)
                identity = f"{os.path.realpath(tok_file)}:{stat.st_size}:{stat.st_mtime_ns}:{len(merges)}"
                key = hashlib.sha256(identity.encode()).hexdigest()[:32]
                cache_path = os.path.join(cache_root, key + ".pickle")
            except OSError:
                cache_path = None
        if cache_path:
            try:
                os.makedirs(cache_root, exist_ok=True)
                fd, tmp = tempfile.mkstemp(prefix=".committer-", dir=cache_root)
                with os.fdopen(fd, "wb") as stream:
                    pickle.dump({"identity": identity, "rank": rank, "left": left},
                                stream, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, cache_path)
            except OSError:
                try:
                    os.unlink(tmp)
                except (OSError, UnboundLocalError):
                    pass
        return rank, left

    # ---------- 公共接口 ----------
    @staticmethod
    def partial_tail(history: bytes) -> bytes:
        """history 末尾未完成 UTF-8 字符的字节（0~3 个）。"""
        for k in range(1, min(4, len(history) + 1)):
            b = history[-k]
            if b < 0x80:
                return b""
            if b >= 0xC0:                                   # lead byte
                need = 2 if b < 0xE0 else 3 if b < 0xF0 else 4
                return history[-k:] if k < need else b""
        return b""

    def pretoken_tail(self, history: bytes, window: int = 64) -> bytes:
        """history 末尾那个（可能仍在继续的）pretoken 的字节，含末尾未完成字符的字节。作为 prefix 传入。"""
        part = self.partial_tail(history)
        core = history[:len(history) - len(part)][-window:]
        i = 0
        while i < len(core) and 0x80 <= core[i] <= 0xBF:     # 跳过窗口开头的续字节
            i += 1
        core = core[i:]
        try:
            s = core.decode("utf-8")
        except UnicodeDecodeError:
            return part
        parts = self.PT.pre_tokenize_str(s)
        if not parts:
            return part
        st = parts[-1][1][0]
        return s[st:].encode("utf-8") + part

    def first_token(self, pending: bytes, prefix: bytes = b"") -> int:
        return self._first_token(pending, prefix)

    def first_token_closed(self, pending: bytes, prefix: bytes = b"") -> int:
        o = len(prefix)
        s = self._decodable(prefix + pending)
        if s:
            tok = self._token_at(s, o)
            if tok is not None:
                return tok
        return self._bytes_first_piece(pending) if pending else None

    def guess(self, pending: bytes, prefix: bytes = b"") -> int:
        return self.first_token_closed(pending, prefix)

    # ---------- 实现 ----------
    def _token_at(self, s: str, o: int):
        """encode(s) 中恰好从字节偏移 o 开始的 token id；没有边界落在 o 上则 None。
        有 normalizer 且 s 不是 NFC 时编码器会改写字节，偏移不再对应，返回 None（保守）。"""
        if self.has_normalizer and not unicodedata.is_normalized("NFC", s):
            return None
        ids = self.tok.encode(s, add_special_tokens=False)
        pos = 0
        for i in ids:
            if pos == o:
                return i
            if pos > o:
                return None
            pos += len(self.id_bytes.get(i, b""))
        return None

    def _bytes_first_piece(self, r: bytes):
        """绕过 pretokenizer，直接用 BPE 模型切字节串 r，取首片（每个字节都是 token，必有结果）。"""
        chars = "".join(self.ENC[b] for b in r)
        toks = self.tok.backend_tokenizer.model.tokenize(chars)
        return toks[0].id if toks else None

    def _decodable(self, p):
        for cut in range(len(p), max(len(p) - 4, 0), -1):
            try:
                return p[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
        return None

    def _first_token(self, p: bytes, prefix: bytes = b""):
        if not p:
            return None
        o = len(prefix)
        s = self._decodable(prefix + p)
        if not s or len(s.encode("utf-8")) <= o:
            return None
        sb = s.encode("utf-8")
        r = sb[o:]                                    # 边界之后的（可解码部分的）字节
        tid = self._token_at(s, o)
        if tid is None:                               # 规范切分在边界处没有 token 起点（或非 NFC 输入）
            return None
        f = self.id_bytes.get(tid)
        if f is None:
            return None
        # 1. 含边界的 pretoken 已闭合 -> 精确
        parts = self.PT.pre_tokenize_str(s)
        for j, (_, (st, en)) in enumerate(parts):
            st_b, en_b = len(s[:st].encode("utf-8")), len(s[:en].encode("utf-8"))
            if st_b <= o < en_b:
                # 闭合规则（来自 pretokenizer 正则）：非空白 pretoken 一旦有后继 pretoken 即闭合；
                # 空白 pretoken 要等到其后出现非空白字符（\s*[\r\n]+ 可以把 "\n" + 空格 + "\n" 重新并成一个）
                if j + 1 < len(parts) and (not s[st:en].isspace() or not s[en:].isspace()):
                    return tid
                break
        c, k = len(f), len(r)
        # 2. 跨越检查（快路径）
        if c <= k and (self.core.spanning_ok(r, c) if self.core else self._spanning_ok(r, c, k)):
            return tid
        # 3. merge 模拟
        if self.core:
            t = self.core.possible_first([self.byte_id[b] for b in r], self.byte_id)
            return t if t >= 0 else None
        chars = "".join(self.ENC[b] for b in r)
        S = self._possible_firsts(chars)
        if S is not None and len(S) == 1:
            t = next(iter(S))
            return self.bytes_id.get(bytes(self.DEC[ch] for ch in t))
        return None

    def _spanning_ok(self, p, c, k):
        TOKS, TOKSET, LMAX = self.TOKS, self.TOKSET, self.LMAX
        for a in range(max(0, c - LMAX + 1), c):
            for b in range(c + 1, min(k, a + LMAX) + 1):
                if p[a:b] in TOKSET:
                    return False
            q = p[a:k]
            if len(q) < LMAX:
                i = bisect.bisect_left(TOKS, q)
                while i < len(TOKS) and TOKS[i].startswith(q):
                    if len(TOKS[i]) > max(len(q), c - a):
                        return False
                    i += 1
        return True

    def _det_bpe_impl(self, pieces):
        ps = list(pieces)
        while True:
            best, bi = None, -1
            for i in range(len(ps) - 1):
                r = self.RANK.get((ps[i], ps[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                return tuple(ps)
            ps[bi:bi + 2] = [ps[bi] + ps[bi + 1]]        # 只合并最小 rank 对的最左一次出现

    def _selfd_impl(self, tok):
        return self._det_bpe(tuple(tok)) == (tok,)

    def _possible_firsts(self, chars):
        start = tuple(chars)
        seen = {start}
        stack = [start]
        S = set()
        while stack:
            st = stack.pop()
            S.add(self._det_bpe(st)[0])                  # pretoken 在此结束
            if len(S) > 1:
                return S
            best, bi = None, -1
            for i in range(len(st) - 1):
                r = self.RANK.get((st[i], st[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is not None:                          # 已知 piece 间的下一次 merge（最左一次出现）
                nx = st[:bi] + (st[bi] + st[bi + 1],) + st[bi + 2:]
                if nx not in seen:
                    seen.add(nx); stack.append(nx)
            pn = st[-1]                                   # 末尾 piece 与未知延续合并
            for r, w in self.LEFT.get(pn, []):
                if self._selfd(r):
                    nx = st[:-1] + (w,)
                    if nx not in seen:
                        seen.add(nx); stack.append(nx)
        return S


if __name__ == "__main__":
    cm = Committer("deepseek-ai/DeepSeek-V4-Flash")
    for s in [b" TP", b" TP5", b" TPS", b" KRAS", b" KRAS ", "每一".encode(), "每一条留".encode(), b"batching", b"batching,"]:
        t = cm.first_token(s)
        print(f"{s!r:22} -> {t} {cm.id_bytes.get(t) if t is not None else ''}")
