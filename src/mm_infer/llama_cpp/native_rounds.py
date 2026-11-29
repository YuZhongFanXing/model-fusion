"""Tree columns executed together with explicit sequence ancestry in llama.cpp."""
from concurrent.futures import ThreadPoolExecutor
import atexit
import os
import time

from mm_infer.protocol.phase3 import ColumnTopKResult
from .tree_rounds import LlamaCppTreeRounds

_TREE_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="llama-tree")
atexit.register(_TREE_POOL.shutdown, wait=True, cancel_futures=True)


class NativeLlamaTreeRounds(LlamaCppTreeRounds):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Kept separate from the protocol's forward_seconds so a benchmark
        # can distinguish the two tree workers even when they share a GPU.
        self.metrics = {
            "rounds": 0, "domain_seconds": 0.0, "base_seconds": 0.0,
            "tree_wall_seconds": 0.0,
            "fallback_rounds": 0, "fallback_rows": 0,
        }
        # The two model workers are persistent for the lifetime of a request.
        # Reusing this pool avoids constructing/joining two Python threads on
        # every tree round while preserving the existing parallel ordering.
        # The worker processes persist across requests. Reuse the coordinator
        # pool as well; constructing and joining two threads per request was
        # visible in short Gateway workloads.
        self._pool = _TREE_POOL
        self.failed_requests = set()

    def round_topks(self, request_id, round_id, *, domain_paths, base_paths, on_inflight=None):
        if request_id in self.failed_requests:
            raise RuntimeError('auxiliary request is fenced after a partial commit failure')
        # Both inputs are already stable token sequences; comparing them
        # directly avoids allocating two tuple-of-tuples copies every round.
        if domain_paths != base_paths:
            raise ValueError("Base/Domain path mismatch")
        prefix = self.prefixes[request_id]
        capacity = getattr(self, 'auxiliary_context', None)
        if capacity is not None and len(prefix) + max(map(len, domain_paths), default=0) + 1 > capacity:
            raise ValueError('auxiliary tree exceeds physical context with next-token guard')

        def run(worker):
            started = time.perf_counter()
            result = worker.score_tree(request_id, prefix, domain_paths, self.top_k)
            fallback_recurrent = bool(result.get("fallback_recurrent"))
            rows = result["rows"]
            if isinstance(rows, dict):
                # Native worker returns structured arrays backed by one binary
                # frame.  Convert only the final tuple view required by the
                # Phase3 protocol, avoiding per-row dict/list allocations.
                token_ids = tuple(tuple(row) for row in rows["token_ids"].tolist())
                logits = tuple(tuple(row) for row in rows["logits"].tolist())
                normalizers = tuple(rows["log_normalizers"].tolist())
            else:
                token_ids = tuple(tuple(r["token_ids"]) for r in rows)
                logits = tuple(tuple(r["logits"]) for r in rows)
                normalizers = tuple(float(r["log_normalizer"]) for r in rows)
            return (ColumnTopKResult(
                request_id=request_id, round_id=round_id,
                token_ids=token_ids, logits=logits,
                log_normalizers=normalizers,
                forward_seconds=time.perf_counter()-started),
                fallback_recurrent, len(domain_paths))

        # The original Phase3 route submits Base and Domain together.  Keep
        # that scheduling contract even when both workers share a device: the
        # two forwards are independent tree columns and their results are
        # joined before the unchanged fusion/commit path.  A serial fallback
        # remains available only for an explicit resource diagnostic; it must
        # never silently become the production default.
        same_gpu = getattr(self.domain, "gpu", None) == getattr(self.base, "gpu", None)
        timeout_s = float(os.getenv("MM_INFER_LLAMA_TREE_TIMEOUT_S", "120"))
        serial_same_gpu = os.getenv("MM_INFER_LLAMA_SERIAL_SAME_GPU") == "1"
        if same_gpu and serial_same_gpu:
            tree_started = time.perf_counter()
            d = self._pool.submit(run, self.domain)
            b = None
            try:
                d_result = d.result(timeout=timeout_s)
                b = self._pool.submit(run, self.base)
                if on_inflight:
                    on_inflight()
                result = d_result, b.result(timeout=timeout_s)
            except Exception:
                d.cancel()
                if b is not None:
                    b.cancel()
                raise
        else:
            tree_started = time.perf_counter()
            d, b = self._pool.submit(run, self.domain), self._pool.submit(run, self.base)
            # Match the original Phase3 contract: publish the in-flight
            # frontier immediately after both workers are submitted, before
            # waiting for their captures.  The callback does not alter result
            # ordering; it lets the surrounding lifecycle overlap its own
            # bookkeeping with the two independent forwards.
            if on_inflight:
                on_inflight()
            try:
                result = d.result(timeout=timeout_s), b.result(timeout=timeout_s)
            except Exception:
                d.cancel()
                b.cancel()
                raise
        d_result, d_fallback, d_rows = result[0]
        b_result, b_fallback, b_rows = result[1]
        self.metrics["rounds"] += 1
        self.metrics["domain_seconds"] += d_result.forward_seconds
        self.metrics["base_seconds"] += b_result.forward_seconds
        self.metrics["tree_wall_seconds"] += time.perf_counter() - tree_started
        fallback = int(d_fallback) + int(b_fallback)
        self.metrics["fallback_rounds"] += fallback
        self.metrics["fallback_rows"] += int(d_rows if d_fallback else 0)
        self.metrics["fallback_rows"] += int(b_rows if b_fallback else 0)
        for path in domain_paths:
            self.verified.update(tuple(path[:i]) for i in range(len(path)+1))
        return d_result, b_result

    def commit(self, request_id, accepted_domain_tokens, *, finished=False):
        if request_id in self.failed_requests:
            raise RuntimeError('auxiliary request is fenced after a partial commit failure')
        capacity = getattr(self, 'auxiliary_context', None)
        if capacity is not None and len(self.prefixes[request_id]) + len(accepted_domain_tokens) + self.depth + 1 > capacity:
            raise ValueError('auxiliary commit exceeds physical context with tree reserve')
        futures = [self._pool.submit(w.commit, request_id, accepted_domain_tokens)
                   for w in (self.base, self.domain)]
        error = None
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                error = exc
        if error is not None:
            self.failed_requests.add(request_id)
            raise error
        self.prefixes[request_id].extend(accepted_domain_tokens)
        if finished:
            self.abort_request(request_id)

    def abort_request(self, request_id):
        self.failed_requests.discard(request_id)
        if self._pool is None:
            super().abort_request(request_id)
            return
        try:
            futures = [self._pool.submit(w.abort, request_id)
                       for w in (self.base, self.domain)]
            for future in futures:
                future.result()
            super().abort_request(request_id)
        finally:
            # The pool is backend-scoped and must remain available to the next
            # request. Worker aborts above still provide request isolation.
            pass
