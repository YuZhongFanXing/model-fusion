"""Phase 3 domain runner: converter-hub sessions over resident fence workers.

Mirrors DualVllmDomainRunner (dual_vllm_runner.py:431+) as a DomainRunner
seam for runtime.py, replacing the Phase 2 per-step diff with the Phase 3
cross-tokenizer payload built by mm_infer.domain.phase3_hub.Phase3HubSession.

Engine access is exclusively through DualVllmWorker.request (the sanctioned
framing/lock/error client, worker_process.py:130-163) and
protocol.phase2_contract.RequestTarget/DomainTargetBatchItem for the runtime
contract (domain/runner.py:71+).
"""
from __future__ import annotations

import os

from mm_infer.observability.phase3_visualization import (
    TRACE_ENV, append_event, commit_event,
)
from mm_infer.phase3_validation.types import SpecialSymbol
from typing import Callable

from mm_infer.domain.phase3_hub import (
    DualTreeVerifyAdapter,
    Phase3HubSession,
)
from mm_infer.domain.phase3_tree_rounds import Phase3TreeRounds
from mm_infer.domain.runner import DomainRunner, DomainTargetExecution
from mm_infer.protocol.phase2_contract import EnginePhase, TargetPhase


class Phase3DomainRunner(DomainRunner):
    """Domain runner computing cross-tokenizer payloads on base+domain trees."""

    commit_canonical_consumes_main_tokens = True
    fail_fast_execution = True

    def __init__(
        self,
        *,
        trigger,
        max_model_len: int,
        width: int,
        depth: int,
        session_factory: Callable[[str, list[int], Phase3TreeRounds],
                                  Phase3HubSession],
        main_token_piece: Callable,
        top_k: int = 64,
        kv_commit_write: bool = False,
        rounds_factory: Callable | None = None,
    ) -> None:
        if type(kv_commit_write) is not bool:
            raise ValueError("kv_commit_write must be a boolean")
        self.kv_commit_write = kv_commit_write
        self._rounds_factory = rounds_factory
        self.trigger = trigger
        self.max_model_len = max_model_len
        self.width = width
        self.depth = depth
        self.top_k = top_k
        self._session_factory = session_factory
        self._main_token_piece = main_token_piece
        self.contexts: dict[str, list[int]] = {}
        self.sessions: dict[str, Phase3HubSession] = {}
        self.wasted_forwards: dict[str, int] = {}
        self.rebuild_events: dict[str, int] = {}
        self._visualization_parts: dict[str, list[bytes | SpecialSymbol]] = {}

    def preload(self) -> None:
        self.trigger.preload()

    def _rounds_for(self, request_id: str) -> Phase3TreeRounds:
        if self._rounds_factory is not None:
            return self._rounds_factory(request_id)
        base = self.trigger._worker("base")
        domain = self.trigger._worker("domain")
        return Phase3TreeRounds(
            base=base, domain=domain,
            width=self.width, depth=self.depth,
            top_k=self.top_k,
            kv_commit_write=self.kv_commit_write,
        )

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        *,
        cache_salt: str = "",
    ) -> None:
        if request_id in self.contexts:
            raise RuntimeError(f"duplicate Phase 3 request {request_id}")
        if not prompt_token_ids:
            raise ValueError("prompt_token_ids must not be empty")
        if len(prompt_token_ids) > self.max_model_len:
            raise ValueError(
                f"prompt exceeds max_model_len: {len(prompt_token_ids)} > "
                f"{self.max_model_len}"
            )
        rounds = self._rounds_for(request_id)
        try:
            session = self._session_factory(request_id, list(prompt_token_ids), rounds)
        except Exception:
            if hasattr(rounds, "abort_request"):
                rounds.abort_request(request_id)
                raise
            for worker in (rounds.base, rounds.domain):
                try:
                    worker.request({"operation": "abort_request", "request_id": request_id})
                except Exception:
                    import traceback
                    traceback.print_exc()
            raise
        self.contexts[request_id] = list(prompt_token_ids)
        self.sessions[request_id] = session
        path = os.environ.get(TRACE_ENV)
        if path:
            session.visualization_path = path
            self._visualization_parts[request_id] = []
        self.wasted_forwards[request_id] = 0
        self.rebuild_events[request_id] = 0

    def open_view(self, request_id: str, prompt_token_ids: tuple[int, ...], *,
                  cache_salt: str = "") -> None:
        self.add_request(request_id, list(prompt_token_ids), cache_salt=cache_salt)

    def context_for(self, request_id: str) -> list[int]:
        return list(self.contexts[request_id])

    def has_request(self, request_id: str) -> bool:
        return request_id in self.sessions

    def _commit_main(self, request_id: str, token_ids: tuple[int, ...], *,
                     finished: bool) -> object:
        session = self.sessions.get(request_id)
        if session is None:
            raise RuntimeError(f"commit for unknown Phase 3 request {request_id}")
        committed_domain = []
        context_after = list(self.contexts[request_id])
        visualization_pieces = []
        for token_id in token_ids:
            piece = self._main_token_piece(int(token_id))
            update, needs_rebuild = session.commit_main(piece)
            context_after.append(int(token_id))
            committed_domain.extend(update.committed_domain_tokens)
            self.rebuild_events[request_id] += int(update.rebuild_events)
            if needs_rebuild:
                # Native Qwen3.5 can rebuild the invalidated tree on the next
                # scheduler round.  The default dual-vLLM contract remains
                # fail-fast; this branch is enabled only by the native
                # adapter's explicit boundary compatibility flag.
                if os.getenv("MM_INFER_PHASE3_ALLOW_NATIVE_REBUILD") != "1":
                    raise RuntimeError(
                        "Domain acceptance requested a rebuild; extra forwards are forbidden"
                    )
            if getattr(session, "visualization_path", None) is not None:
                self._visualization_parts[request_id].append(piece)
                visualization_pieces.append(piece)
        if visualization_pieces:
            session.visualization_main_text = self._visualization_text(
                self._visualization_parts[request_id])
            pending = session.visualization_pending
            if pending is not None:
                append_event(session.visualization_path, commit_event(
                    request_id, pending, tuple(token_ids),
                    tuple(visualization_pieces), tuple(committed_domain),
                    session.visualization_main_text,
                ))
                session.visualization_pending = None
        if finished:
            session.rounds.emit_diagnostics(request_id, complete=True)
            self.abort_request(request_id)
        else:
            self.contexts[request_id] = context_after
        from mm_infer.domain.runner import DomainCommitTrace
        return DomainCommitTrace(
            request_id=request_id,
            committed_token_ids=committed_domain,
            local_argmax_token_id=(committed_domain[-1] if committed_domain else -1),
            finished=finished,
            context_token_ids_after_commit=context_after,
        )

    @staticmethod
    def _visualization_text(parts: list[bytes | SpecialSymbol]) -> str:
        # Decode across token boundaries so split UTF-8 sequences are not lost.
        text = []
        data = bytearray()
        for piece in parts:
            if isinstance(piece, SpecialSymbol):
                text.append(data.decode("utf-8", "replace"))
                data.clear()
                text.append(f"<special:{piece.name}>")
            else:
                data.extend(piece)
        text.append(data.decode("utf-8", "replace"))
        return "".join(text)

    def commit_canonical(self, request_id: str, token_ids: tuple[int, ...], *,
                         finished: bool):
        return self._commit_main(request_id, token_ids, finished=finished)

    def commit_tokens(self, request_id: str, token_ids: tuple[int, ...]) -> None:
        self._commit_main(request_id, token_ids, finished=False)

    def abort_view(self, request_id: str) -> None:
        self.abort_request(request_id)

    def prepare_target_batch(self, items):
        results = {}
        for item in items:
            request_id = item.request_id
            session = self.sessions.get(request_id)
            if session is None:
                results[request_id] = RuntimeError(
                    f"unknown Phase 3 request {request_id}")
                continue
            try:
                if item.target.phase == TargetPhase.WARM:
                    results[request_id] = DomainTargetExecution(
                        base_phase=EnginePhase.WARM_READY,
                        domain_phase=EnginePhase.WARM_READY,
                        base_num_computed_tokens=int(item.target.max_computed_tokens),
                        domain_num_computed_tokens=int(item.target.max_computed_tokens),
                    )
                    continue
                payload = session.build_payload()
            except Exception:
                # KV/engine invariants must reach the main-thread service owner.
                raise
            rounds = session.rounds
            results[request_id] = DomainTargetExecution(
                base_phase=EnginePhase.LOGITS_READY,
                domain_phase=EnginePhase.LOGITS_READY,
                base_num_computed_tokens=int(item.target.max_computed_tokens),
                domain_num_computed_tokens=int(item.target.max_computed_tokens),
                phase3_payload=payload.to_protocol(),
                wasted_forwards=self.wasted_forwards.get(request_id, 0),
                rebuild_events=self.rebuild_events.get(request_id, 0),
            )
        return results

    def prepare_target(self, request_id, target, *, step_id, dispatch_id):
        from mm_infer.domain.runner import DomainTargetBatchItem
        item = DomainTargetBatchItem(request_id, target, step_id, dispatch_id)
        result = self.prepare_target_batch([item])[request_id]
        if isinstance(result, Exception):
            raise result
        return result

    def abort_request(self, request_id: str) -> None:
        session = self.sessions.pop(request_id, None)
        self.contexts.pop(request_id, None)
        self.wasted_forwards.pop(request_id, None)
        self.rebuild_events.pop(request_id, None)
        self._visualization_parts.pop(request_id, None)
        if session is None:
            return
        session.rounds.retire(request_id)
        if hasattr(session.rounds, "abort_request"):
            session.rounds.abort_request(request_id)
            return
        for worker in (session.rounds.base, session.rounds.domain):
            worker.request({"operation": "abort_request",
                            "request_id": request_id})

    def close(self) -> None:
        for request_id in list(self.sessions):
            self.abort_request(request_id)
        self.trigger.close()
