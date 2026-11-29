"""Adapters for the standalone Phase 3 attachment implementations."""

from __future__ import annotations

import importlib.util
from functools import lru_cache
import os
from pathlib import Path
import sys
import time
from types import ModuleType
from typing import Mapping

from mm_infer.observability import latency_trace as latency


class AttachmentCommitter:
    """Load and expose the attachment Committer without making it a package."""

    def __init__(
        self,
        script_path: str | Path,
        tokenizer_path: str | Path,
        *,
        fast: bool = False,
    ) -> None:
        path = Path(script_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        module = self._load_module(path)
        script_dir = str(path.parent)
        inserted = script_dir not in sys.path
        if inserted:
            sys.path.insert(0, script_dir)
        try:
            self._implementation = module.Committer(str(tokenizer_path), fast=fast)
        finally:
            if inserted:
                sys.path.remove(script_dir)
        # Tokenizer boundary checks are pure for a resident committer.  A
        # bounded cache avoids re-encoding identical (pending, prefix) pairs
        # during tree expansion without allowing request history to grow
        # memory without limit.
        cache_size = int(os.getenv("MM_INFER_PHASE3_COMMITTER_CACHE_SIZE", "8192"))
        if cache_size < 0:
            raise ValueError("MM_INFER_PHASE3_COMMITTER_CACHE_SIZE must be non-negative")
        if cache_size:
            self._first_token_cached = lru_cache(maxsize=cache_size)(
                self._implementation.first_token
            )
            self._first_token_closed_cached = lru_cache(maxsize=cache_size)(
                self._implementation.first_token_closed
            )
            self._guess_cached = lru_cache(maxsize=cache_size)(
                self._implementation.guess
            )
        self.call_count = 0
        self.elapsed_seconds = 0.0

    def _timed(self, method, *args):
        if os.getenv("MM_INFER_PHASE3_WORKER_METRICS", "1") == "0":
            return method(*args)
        started = time.perf_counter()
        try:
            if latency.committer_cpu_enabled():
                with latency.cpu_scope(
                    "committer." + method.__name__,
                    fast_core=self.using_fast_core,
                ):
                    return method(*args)
            return method(*args)
        finally:
            self.call_count += 1
            self.elapsed_seconds += time.perf_counter() - started

    @staticmethod
    def _load_module(path: Path) -> ModuleType:
        module_name = f"mm_infer_phase3_attachment_{abs(hash(path))}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load attachment module from {path}")
        module = importlib.util.module_from_spec(spec)
        script_dir = str(path.parent)
        original_path = list(sys.path)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path[:] = original_path
        return module

    @property
    def tokenizer(self):
        return self._implementation.tok

    @property
    def id_bytes(self):
        return self._implementation.id_bytes

    @property
    def special_ids(self):
        """All tokenizer-added IDs excluded from the committer byte model."""
        return self._implementation.special_ids

    @property
    def using_fast_core(self) -> bool:
        return self._implementation.core is not None

    def first_token(self, pending: bytes, prefix: bytes = b"") -> int | None:
        method = getattr(self, "_first_token_cached", self._implementation.first_token)
        return self._timed(method, pending, prefix)

    def first_token_closed(
        self, pending: bytes, prefix: bytes = b""
    ) -> int | None:
        method = getattr(
            self, "_first_token_closed_cached", self._implementation.first_token_closed
        )
        return self._timed(method, pending, prefix)

    def guess(self, pending: bytes, prefix: bytes = b"") -> int | None:
        method = getattr(self, "_guess_cached", self._implementation.guess)
        return self._timed(method, pending, prefix)

    def pretoken_tail(self, history: bytes) -> bytes:
        return self._timed(self._implementation.pretoken_tail, history)


class AttachmentCorpusAssigner:
    """Load the attachment FM-index assigner and keep its index resident."""

    def __init__(
        self,
        assigner_script: str | Path,
        index_path: str | Path,
        committer: AttachmentCommitter,
        *,
        n_samples: int = 10,
        seed: int = 0,
        min_count: int = 20,
        max_ctx: int = 64,
        max_extra: int = 24,
        check_every: int = 16,
    ) -> None:
        path = Path(assigner_script).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        import time as _tf
        _t0 = _tf.monotonic()
        self._module = AttachmentCommitter._load_module(path)
        _t1 = _tf.monotonic()
        self._index = self._module.fmgate.open(
            self._module.fmgate, str(Path(index_path).resolve())
        )
        print("ATTACH-INIT module_exec_ms=%.1f fmgate_open_ms=%.1f idx=%s"
              % ((_t1 - _t0) * 1000,
                 (_tf.monotonic() - _t1) * 1000,
                 Path(index_path).name), flush=True)
        self._committer = committer
        self._kwargs = {
            "n_samples": n_samples,
            "seed": seed,
            "min_count": min_count,
            "max_ctx": max_ctx,
            "max_extra": max_extra,
            "check_every": check_every,
        }
        self.call_count = 0
        self.elapsed_seconds = 0.0

    @property
    def index_size(self) -> int:
        return self._index.size()

    @property
    def index_bytes(self) -> int:
        return self._index.index_bytes()

    def assign(
        self, context: bytes, pending: bytes, prefix: bytes = b""
    ) -> Mapping[int, float]:
        del prefix
        started = time.perf_counter()
        committer_before = getattr(self._committer, "elapsed_seconds", 0.0)
        try:
            return self._module.assign(
                self._index,
                self._committer,
                context,
                pending,
                **self._kwargs,
            )
        finally:
            self.call_count += 1
            inclusive = time.perf_counter() - started
            committer_delta = (
                getattr(self._committer, "elapsed_seconds", 0.0) - committer_before
            )
            self.elapsed_seconds += max(0.0, inclusive - committer_delta)
