"""Two-model adapter backed by persistent PyTorch worker processes."""

from __future__ import annotations

from multiprocessing.connection import Connection
import gc
import os
import time
from typing import Mapping, Sequence

from mm_infer.phase3_validation.types import SpecialSymbol, TokenPiece


def torch_model_worker(
    connection: Connection,
    *,
    cuda_device: str,
    model_path: str,
    top_k: int,
    tree_width: int,
    max_depth: int,
) -> None:
    use_cpu = cuda_device.strip().lower() == "cpu"
    if not use_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_device
    torch = None
    model = None
    adapter = None
    try:
        import torch
        from transformers import AutoModelForCausalLM

        from mm_infer.phase3_validation.torch_model import TorchCausalModelAdapter

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        ).to("cpu" if use_cpu else "cuda:0")
        model.eval()
        connection.send({"status": "ready"})
        while True:
            request = connection.recv()
            command = request["command"]
            if command == "close":
                # The parent must not report completion until this worker has
                # actually destroyed its model and CUDA context allocations.
                adapter = None
                model = None
                gc.collect()
                if not use_cpu and torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                connection.send({"status": "closed"})
                return
            if command == "set_prefix":
                adapter = TorchCausalModelAdapter(
                    model,
                    prefix_ids=request["prefix_ids"],
                    token_pieces={},
                    top_k=top_k,
                    pad_token_id=request["pad_token_id"],
                    max_batch_rows=tree_width,
                    tree_attention=True,
                    tree_depth=max_depth,
                )
                connection.send({"status": "ok"})
                continue
            if command == "advance_prefix":
                if adapter is None:
                    raise RuntimeError("worker prefix has not been initialized")
                adapter.advance_prefix(request["token_ids"])
                connection.send({"status": "ok"})
                continue
            if command != "next":
                raise ValueError(f"unknown worker command: {command}")
            if adapter is None:
                raise RuntimeError("worker prefix has not been initialized")
            before_calls = adapter.forward_calls
            before_rows = adapter.forward_rows
            before_seconds = adapter.forward_seconds
            started = time.perf_counter()
            rows = adapter.next_distributions(
                request["paths"],
                candidate_token_ids=request.get("candidate_token_ids"),
                candidate_top_k=request.get("candidate_top_k", 0),
            )
            connection.send(
                {
                    "rows": [list(row[0].items()) for row in rows],
                    "forward_calls": adapter.forward_calls - before_calls,
                    "forward_rows": adapter.forward_rows - before_rows,
                    "forward_seconds": adapter.forward_seconds - before_seconds,
                    "wall_seconds": time.perf_counter() - started,
                }
            )
    except BaseException as exc:
        try:
            connection.send(
                {"status": "error", "type": type(exc).__name__, "message": str(exc)}
            )
        finally:
            raise
    finally:
        adapter = None
        model = None
        gc.collect()
        if torch is not None and not use_cpu and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
        connection.close()


class RemoteDualModelAdapter:
    """Expose Domain and Base workers as one shared-support model adapter."""

    def __init__(
        self,
        domain_connection: Connection,
        base_connection: Connection,
        *,
        token_pieces: Mapping[int, bytes],
        special_tokens: Mapping[int, str] | None = None,
    ) -> None:
        self._domain = domain_connection
        self._base = base_connection
        self._token_pieces = token_pieces
        self._special_tokens = dict(special_tokens or {})
        self.forward_calls = 0
        self.forward_rows = 0
        self.forward_seconds = 0.0
        self.domain_forward_calls = 0
        self.base_forward_calls = 0
        self.domain_forward_seconds = 0.0
        self.base_forward_seconds = 0.0
        self.debug_calls = []

    @property
    def model_count(self) -> int:
        return 2

    @property
    def token_pieces(self) -> Mapping[int, bytes]:
        return self._token_pieces

    @property
    def special_tokens(self) -> Mapping[int, str]:
        return self._special_tokens

    def set_prefix(self, prefix_ids: Sequence[int], *, pad_token_id: int) -> None:
        request = {
            "command": "set_prefix",
            "prefix_ids": tuple(int(token_id) for token_id in prefix_ids),
            "pad_token_id": int(pad_token_id),
        }
        self._domain.send(request)
        self._base.send(request)
        self._require_ok(self._domain.recv())
        self._require_ok(self._base.recv())
        self.forward_calls = 0
        self.forward_rows = 0
        self.forward_seconds = 0.0
        self.domain_forward_calls = 0
        self.base_forward_calls = 0
        self.domain_forward_seconds = 0.0
        self.base_forward_seconds = 0.0

    def next_distributions(
        self,
        paths: Sequence[tuple[int, ...]],
        *,
        candidate_token_ids: Sequence[Sequence[int]] | None = None,
        candidate_top_k: int = 0,
    ) -> Sequence[tuple[Mapping[int, float], ...]]:
        if not paths:
            return []
        request = {
            "command": "next",
            "paths": tuple(paths),
            "candidate_token_ids": (
                tuple(tuple(pool) for pool in candidate_token_ids)
                if candidate_token_ids is not None
                else None
            ),
            "candidate_top_k": int(candidate_top_k),
        }
        self._domain.send(request)
        self._base.send(request)
        domain = self._domain.recv()
        base = self._base.recv()
        self._require_rows(domain)
        self._require_rows(base)
        if len(domain["rows"]) != len(base["rows"]):
            raise ValueError("Domain and Base workers returned different row counts")
        for field in ("forward_calls", "forward_rows"):
            if domain[field] != base[field]:
                raise ValueError(
                    "Domain and Base must execute the same shared tree work: "
                    f"{field} differs ({domain[field]} != {base[field]})"
                )
        self.domain_forward_calls += domain["forward_calls"]
        self.base_forward_calls += base["forward_calls"]
        self.domain_forward_seconds += domain["forward_seconds"]
        self.base_forward_seconds += base["forward_seconds"]
        self.forward_calls += domain["forward_calls"]
        self.forward_rows += domain["forward_rows"]
        self.forward_seconds += max(
            domain["forward_seconds"], base["forward_seconds"]
        )
        self.debug_calls.append(
            {
                "paths": [list(path) for path in request["paths"]],
                "domain_rows": domain["rows"],
                "base_rows": base["rows"],
            }
        )
        return [
            (dict(domain_row), dict(base_row))
            for domain_row, base_row in zip(
                domain["rows"], base["rows"], strict=True
            )
        ]

    def advance_prefix(self, token_ids: Sequence[int]) -> None:
        request = {
            "command": "advance_prefix",
            "token_ids": tuple(int(token_id) for token_id in token_ids),
        }
        self._domain.send(request)
        self._base.send(request)
        self._require_ok(self._domain.recv())
        self._require_ok(self._base.recv())

    def token_piece(self, token_id: int) -> TokenPiece:
        if token_id in self._special_tokens:
            return SpecialSymbol(self._special_tokens[token_id])
        try:
            return self._token_pieces[token_id]
        except KeyError:
            return SpecialSymbol(f"UNMAPPED_TOKEN_{token_id}")

    @staticmethod
    def _require_ok(response) -> None:
        if response.get("status") != "ok":
            raise RuntimeError(f"model worker failed: {response}")

    @staticmethod
    def _require_rows(response) -> None:
        if "rows" not in response:
            raise RuntimeError(f"model worker failed: {response}")
