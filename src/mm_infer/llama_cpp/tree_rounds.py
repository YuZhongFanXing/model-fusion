"""Experimental replay tree backend for the existing Phase3 converter.

Each column is evaluated using its complete canonical token prefix. This
provides branch isolation without claiming native tree attention or KV copying.
"""
from concurrent.futures import ThreadPoolExecutor
import time

from mm_infer.protocol.compact_tree_layout import build_compact_tree
from mm_infer.protocol.phase3 import ColumnTopKResult


class LlamaCppTreeRounds:
    def __init__(self, *, base, domain, width=8, depth=8, top_k=64):
        self.base, self.domain = base, domain
        self.width, self.depth, self.top_k = width, depth, top_k
        self.prefixes = {}
        self.verified = set()

    def open(self, request_id, domain_prompt_ids):
        if request_id in self.prefixes or not domain_prompt_ids:
            raise ValueError("duplicate request or empty Domain prompt")
        self.prefixes[request_id] = list(domain_prompt_ids)

    def build_tree(self, paths):
        return build_compact_tree(paths, width=max(1, len(paths)), depth=self.depth,
                                  shared_prefixes=False)

    def round_topks(self, request_id, round_id, *, domain_paths, base_paths,
                   on_inflight=None):
        if tuple(map(tuple, domain_paths)) != tuple(map(tuple, base_paths)):
            raise ValueError("Base and Domain must verify identical paths")
        self.build_tree(domain_paths)
        prefix = self.prefixes[request_id]
        def score(worker):
            started = time.perf_counter()
            rows = []
            for path in domain_paths:
                response = worker.score_tokens(prefix + list(path), top_k=self.top_k)
                candidates = worker.candidates(response)
                if len(candidates) != 1:
                    raise RuntimeError("expected exactly one next-token distribution")
                rows.append(candidates[0]["candidates"])
            return ColumnTopKResult(
                request_id=request_id, round_id=round_id,
                token_ids=tuple(tuple(c["token_id"] for c in row) for row in rows),
                logits=tuple(tuple(c["logprob"] for c in row) for row in rows),
                log_normalizers=(0.0,) * len(rows),
                forward_seconds=time.perf_counter() - started)
        with ThreadPoolExecutor(max_workers=2) as pool:
            domain_future = pool.submit(score, self.domain)
            base_future = pool.submit(score, self.base)
            if on_inflight is not None:
                on_inflight()
            results = domain_future.result(), base_future.result()
        for path in domain_paths:
            self.verified.update(tuple(path[:i]) for i in range(len(path) + 1))
        return results

    def begin_determination(self, request_id):
        self.verified.clear()

    def retire(self, request_id, **kwargs):
        pass  # Complete-prefix replay holds no pending sampler gate.

    def has_verified_path(self, tokens):
        return tuple(tokens) in self.verified

    def has_computed_prefix(self, tokens):
        return bool(tokens) and tuple(tokens[:-1]) in self.verified

    def commit(self, request_id, accepted_domain_tokens, *, finished=False):
        if not accepted_domain_tokens or any(type(t) is not int or t < 0
                                              for t in accepted_domain_tokens):
            raise ValueError("canonical commit requires nonnegative token IDs")
        # Main can choose a path outside the sparse conversion tree. Unlike
        # native KV promotion, replay can materialize that full prefix safely.
        # Do not advance logical state until both external workers accept it.
        prefix = self.prefixes[request_id] + list(accepted_domain_tokens)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker.generate, prefix, max_tokens=0)
                       for worker in (self.base, self.domain)]
            for future in futures:
                future.result()
        self.prefixes[request_id] = prefix
        if finished:
            del self.prefixes[request_id]

    def end_determination(self, request_id):
        self.verified.clear()

    def work_snapshot(self, request_id, *, complete=False):
        return None  # Native vLLM KV work counters do not apply to HTTP replay.

    def abort_request(self, request_id):
        self.prefixes.pop(request_id, None)
        self.verified.clear()

    def emit_diagnostics(self, request_id, *, complete):
        pass  # Native vLLM KV diagnostics are not applicable to replay.
