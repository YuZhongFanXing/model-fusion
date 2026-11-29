"""Converter-hub session loop over resident tree workers.

Each session drives the converter coroutine, obtains Base/Domain tree scores,
and matches column/count commits against its canonical ledger. Engine I/O is
provided by Phase3TreeRounds or the native rounds factory.
"""
from __future__ import annotations

from mm_infer.observability import latency_trace as latency

from dataclasses import dataclass, field
import os
import time
from mm_infer.observability import speed_span
from mm_infer.observability.phase3_visualization import append_event, payload_event
from collections.abc import Sequence

from mm_infer.domain.phase3_tree_rounds import Phase3TreeRounds, advanced_tree_compression_enabled
from mm_infer.phase3_validation.replay import _cpu_counters
from mm_infer.phase3_validation.types import (
    ConversionResult,
    SpecialSymbol,
    TokenPiece,
)
from mm_infer.protocol.phase3 import (
    Phase3MassLedger as ProtocolMassLedger,
    SparseMainVocabDist as ProtocolSparseMainVocabDist,
)


@dataclass(frozen=True)
class TreeProposal:
    request_id: str
    round_id: int
    width: int
    depth: int
    paths: tuple[tuple[int, ...], ...]
    token_ids: tuple[int, ...]
    effective_column_lengths: tuple[int, ...]
    root_prefix: tuple[int, ...]


@dataclass(frozen=True)
class SparseMainVocabDist:
    """Ported verbatim from the deleted domain/phase3_session.py (L34-96)."""

    token_ids: tuple[int, ...]
    model_logprobs: tuple[tuple[float, ...], ...]
    ledgers: tuple[object, ...]
    forward_count: int
    round_depth: int = 0
    reached_max_depth: bool = False
    committer_seconds: float = 0.0
    assigner_seconds: float = 0.0
    tree_forward_seconds: float = 0.0
    payload_ready_seconds: float = 0.0
    work: object | None = None

    @classmethod
    def from_conversion(cls, result: ConversionResult, **telemetry: object
                        ) -> "SparseMainVocabDist":
        if len(result.distributions) != 2:
            raise ValueError(
                "formal Phase 3 payload requires Domain and Base distributions"
            )
        token_ids = result.distributions[0].token_ids
        if any(item.token_ids != token_ids for item in result.distributions[1:]):
            raise ValueError("Phase 3 model distributions do not share token IDs")
        return cls(
            token_ids=token_ids,
            model_logprobs=tuple(item.logprobs for item in result.distributions),
            ledgers=result.ledgers,
            forward_count=result.trace.forward_count,
            **telemetry,
        )

    def to_protocol(self) -> ProtocolSparseMainVocabDist:
        if len(self.model_logprobs) != 2 or len(self.ledgers) != 2:
            raise ValueError("formal Phase 3 payload requires Domain and Base rows")
        return ProtocolSparseMainVocabDist(
            token_ids=list(self.token_ids),
            domain_logprobs=list(self.model_logprobs[0]),
            base_logprobs=list(self.model_logprobs[1]),
            domain_ledger=_ledger_to_protocol(self.ledgers[0]),
            base_ledger=_ledger_to_protocol(self.ledgers[1]),
            forward_count=self.forward_count,
            round_depth=self.round_depth,
            reached_max_depth=self.reached_max_depth,
            committer_seconds=self.committer_seconds,
            assigner_seconds=self.assigner_seconds,
            tree_forward_seconds=self.tree_forward_seconds,
            payload_ready_seconds=self.payload_ready_seconds,
            work=self.work,
        )


def _ledger_to_protocol(ledger) -> ProtocolMassLedger:
    return ProtocolMassLedger(
        remaining=float(ledger.remaining),
        committed=float(ledger.committed),
        unknown=float(ledger.unknown),
        impossible=float(ledger.impossible),
        ngram=float(ledger.ngram),
        dropped=float(ledger.dropped),
        dropped_topk=float(ledger.dropped_topk),
        dropped_theta=float(ledger.dropped_theta),
        dropped_numeric=float(ledger.dropped_numeric),
    )


class DualTreeVerifyAdapter:
    """converter ModelAdapter: one shared tree verified on base+domain engines.

    Row contract (converter.py _expand_apply L419-424):
      len(distributions) == len(uncached beams); each row is a tuple of
      model_count dicts.  Emission: (domain_rows[i], base_rows[i]) per path.
    """

    model_count = 2

    def __init__(self, *, rounds: Phase3TreeRounds,
                 token_pieces: dict[int, TokenPiece], request_id: str) -> None:
        self._rounds = rounds
        self._token_pieces = dict(token_pieces)
        self._request_id = request_id
        self._stream = None
        self._active_proposal: TreeProposal | None = None
        self._last_verification = None
        self._next_round_id = 0
        self.forward_calls = 0
        self.forward_rows = 0
        self.forward_seconds = 0.0

    def bind_stream(self, stream) -> None:
        if self._stream is not None:
            raise RuntimeError("adapter stream binding is one-shot")
        self._stream = stream

    @property
    def token_pieces(self):
        return self._token_pieces

    def token_piece(self, token_id: int) -> TokenPiece:
        try:
            return self._token_pieces[token_id]
        except KeyError as exc:
            raise ValueError(f"missing token piece for id {token_id}") from exc

    def propose(self, batch: Sequence[Sequence[int]]) -> TreeProposal:
        # Guards ported from the live runtime (L60-67): no verification may be
        # skipped between propose() and the next propose().
        if self._active_proposal is not None and self._last_verification is None:
            raise RuntimeError("the active tree has not produced a verification result")
        layout = self._rounds.build_tree(batch)
        proposal = TreeProposal(
            request_id=self._request_id,
            round_id=self._next_round_id,
            width=self._rounds.width,
            depth=self._rounds.depth,
            paths=layout.paths,
            token_ids=layout.token_ids,
            effective_column_lengths=layout.lengths,
            root_prefix=tuple(self._stream.domain_prefix),
        )
        self._next_round_id += 1
        self._active_proposal = proposal
        self._last_verification = None
        return proposal

    def next_distributions(self, paths: Sequence[tuple[int, ...]], *, on_inflight=None,
                           beam_masses: Sequence[tuple[float, ...]] | None = None
                           ) -> Sequence[tuple]:
        # Prefix strip + width chunking ported from the live driver
        # (runtime L378-395 verify_batches). Physical column order may differ
        # from converter order; rows are restored before returning.
        if not paths:
            if on_inflight is not None:
                on_inflight()
            return []
        if self._stream is None:
            raise RuntimeError("adapter is not bound to a stream")
        prefix = self._stream.domain_prefix
        draft_paths = []
        for path in paths:
            if path[: len(prefix)] != prefix:
                raise ValueError("converter path does not start with the real prefix")
            draft = path[len(prefix):]
            draft_paths.append(draft if isinstance(draft, tuple) else tuple(draft))
        width = self._rounds.width
        order = list(range(len(draft_paths)))
        advanced = beam_masses is not None and advanced_tree_compression_enabled()
        if advanced:
            if len(beam_masses) != len(draft_paths):
                raise ValueError("beam masses must match verification paths")
            if any(len(mass) != self.model_count for mass in beam_masses):
                raise ValueError("beam masses must match the model count")
            # Sort whole ancestor subtrees by the strongest descendant, then
            # recurse. The resulting depth-first order clusters shared prefixes
            # without pretending the two model masses predict Main acceptance.
            scores = tuple(sum(mass) for mass in beam_masses)
            def priority(index):
                return scores[index], -index

            def subtree(indices, depth):
                terminal = [index for index in indices
                            if len(draft_paths[index]) == depth]
                children = {}
                for index in indices:
                    path = draft_paths[index]
                    if len(path) > depth:
                        children.setdefault(path[depth], []).append(index)
                groups = [(terminal, True)] if terminal else []
                groups.extend((group, False) for group in children.values())
                groups.sort(key=lambda item: max(map(priority, item[0])), reverse=True)
                ordered = []
                for group, is_terminal in groups:
                    if is_terminal:
                        ordered.extend(sorted(group, key=priority, reverse=True))
                    else:
                        ordered.extend(subtree(group, depth + 1))
                return ordered

            nonempty = [index for index, path in enumerate(draft_paths) if path]
            # Empty beams have no proposal KV. Keep them after the nonempty
            # trie so the highest-mass *nonempty* beam owns column zero.
            order = subtree(nonempty, 0) + sorted(
                (index for index, path in enumerate(draft_paths) if not path),
                key=priority, reverse=True)
        chunks = [order[start:start + width]
                  for start in range(0, len(order), width)]
        if advanced and len(chunks) > 1:
            chunks = chunks[1:] + chunks[:1]
        out: list[tuple | None] = [None] * len(draft_paths)
        for batch_number, indices in enumerate(chunks):
            batch = tuple(draft_paths[index] for index in indices)
            proposal = self.propose(batch)
            domain_result, base_result = self._rounds.round_topks(
                self._request_id, proposal.round_id,
                domain_paths=batch, base_paths=batch,
                **({"on_inflight": on_inflight} if batch_number == 0 and on_inflight is not None else {}),
            )
            self._validate_pair(proposal, domain_result, base_result)
            self._last_verification = domain_result
            domain_rows = domain_result.probability_rows()
            base_rows = base_result.probability_rows()
            for column, index in enumerate(indices):
                out[index] = (domain_rows[column], base_rows[column])
            self.forward_calls += 2
            self.forward_rows += 2 * len(batch)
            self.forward_seconds += (domain_result.forward_seconds
                                     + base_result.forward_seconds)
        return out

    def _validate_pair(self, proposal: TreeProposal,
                       domain_result, base_result) -> None:
        for label, result in (("domain", domain_result), ("base", base_result)):
            if (result.request_id, result.round_id) != (
                    proposal.request_id, proposal.round_id):
                raise RuntimeError(
                    f"{label} verification result does not match the active tree"
                )
            if len(result.token_ids) != len(proposal.effective_column_lengths):
                raise RuntimeError(
                    f"{label} verification must return one row per column: "
                    f"{len(result.token_ids)} vs "
                    f"{len(proposal.effective_column_lengths)}"
                )

    def matching_column(self, committed: tuple[int, ...]) -> int | None:
        """(column, count) derivation ported verbatim from runtime L231-249."""
        proposal = self._active_proposal
        if proposal is None:
            return None
        if len(committed) > proposal.depth:
            return None
        matches = []
        for column, length in enumerate(proposal.effective_column_lengths):
            if len(committed) > length:
                continue
            path = proposal.paths[column]
            if path[: len(committed)] == committed:
                matches.append(column)
        return matches[0] if matches else None


@dataclass
class Phase3HubSession:
    """One session's converter decision loop."""

    converter: object
    stream: object
    rounds: Phase3TreeRounds
    adapter: DualTreeVerifyAdapter
    context: bytes = b""
    _prepared: dict = field(default_factory=dict)
    visualization_path: str | None = None
    visualization_determination: int = 0
    visualization_pending: int | None = None
    visualization_main_text: str = ""

    def _payload_prepare(self, context, prefix):
        # Ported verbatim from the deleted session L147-166 (MP fields dropped).
        effective_context = context
        effective_prefix = prefix
        cpu_before = _cpu_counters(self.converter, self.stream)
        tree_seconds_before = float(
            getattr(self.converter.model, "forward_seconds", 0.0)
        )
        return {
            "context": effective_context,
            "prefix": effective_prefix,
            "cpu_before": cpu_before,
            "tree_seconds_before": tree_seconds_before,
            "started": time.perf_counter(),
            "latency_started_ns": time.monotonic_ns() if latency.enabled() else None,
        }

    def payload_gen(self, *, context: bytes | None = None, prefix: bytes = b""):
        """Generator form for the converter's sole decision loop."""
        self.rounds.begin_determination(self.adapter._request_id)
        # The converter snapshot is opt-in and starts after the actual worker fence.
        capture = self.visualization_path is not None
        effective_context = self.context if context is None else context
        prepared = self._payload_prepare(effective_context, prefix)
        gen = self.converter.convert_gen(
            self.stream.roots(), context=effective_context, prefix=prefix,
            **({"capture_visualization": True} if capture else {}),
        )
        try:
            plan = next(gen)
            while True:
                plan = gen.send((yield plan))
        except StopIteration as stop:
            conversion = stop.value
        return self._payload_finalize(prepared, conversion)

    def build_payload(self, *, context: bytes | None = None, prefix: bytes = b""):
        gen = self.payload_gen(
            context=self.context if context is None else context,
            prefix=prefix,
        )
        try:
            plan = next(gen)
        except StopIteration as stop:
            return stop.value
        while True:
            distributions = self.adapter.next_distributions(
                plan[2], beam_masses=[beam.mass for beam in plan[1]],
                **({"on_inflight": plan[4]} if plan[4] is not None else {}))
            try:
                plan = gen.send(distributions)
            except StopIteration as stop:
                return stop.value

    def _payload_finalize(self, prepared, conversion):
        # Ported from the deleted session L210-260 minus MP telemetry.
        # Lesson kept verbatim as comment: never replay a consolidated
        # acceptance tree here - only a conversion forward may populate draft
        # KV slots (a hidden extra forward per Main token was the old bug).
        # Release the shared workers after logical verification. The next
        # fused trunk computes canonical KV as needed after Main commits.
        self.rounds.retire(self.adapter._request_id)
        if latency.enabled():
            latency.mark("domain.payload.start", at_ns=prepared["latency_started_ns"], request_id=self.adapter._request_id)
            latency.mark("domain.payload.end", request_id=self.adapter._request_id)
        payload_ready_seconds = time.perf_counter() - prepared["started"]
        speed_span(self.adapter._request_id, "hub_payload_total", payload_ready_seconds * 1000.0)
        if os.environ.get("MM_INFER_PHASE3_TRACE_ROWS") == "1":
            print("SW PAYLOAD ms=%.1f" % (payload_ready_seconds * 1000.0),
                  flush=True)
        # Capture cumulative execution work before the payload is published;
        # retiring a later round must not hide terminal verification work.
        work = self.rounds.work_snapshot(self.adapter._request_id, complete=True)
        tree_forward_seconds = max(
            0.0,
            float(getattr(self.converter.model, "forward_seconds", 0.0))
            - prepared["tree_seconds_before"],
        )
        payload = SparseMainVocabDist.from_conversion(
            conversion,
            round_depth=len(conversion.trace.rounds),
            reached_max_depth=bool(conversion.trace.rounds),
            committer_seconds=getattr(conversion, "committer_seconds", 0.0),
            assigner_seconds=getattr(conversion, "assigner_seconds", 0.0),
            tree_forward_seconds=tree_forward_seconds,
            payload_ready_seconds=payload_ready_seconds,
            work=work,
        )
        if self.visualization_path is not None:
            determination = self.visualization_determination + 1
            append_event(self.visualization_path, payload_event(
                self.adapter._request_id, determination,
                self.visualization_main_text, conversion, payload,
            ))
            self.visualization_determination = determination
            self.visualization_pending = determination
        return payload

    def commit_main(self, piece: TokenPiece):
        """Append the verified canonical path logically; no KV promotion."""
        latency.mark("domain.stream_commit.start", request_id=self.adapter._request_id)
        update = self.stream.append_main(piece)
        latency.mark("domain.stream_commit.end", request_id=self.adapter._request_id)
        if isinstance(piece, bytes):
            self.context += piece
        else:
            self.context = b""
        committed = update.committed_domain_tokens
        if not committed:
            self.rounds.end_determination(self.adapter._request_id)
            if update.rebuilt:
                # A Main tokenizer piece may end in the middle of a Domain
                # token.  The stream has already discarded the invalid tree;
                # native workers can safely rebuild it on the next Phase3
                # round from the unchanged canonical Domain prefix.  Keep the
                # historical fail-fast contract unless the native adapter
                # explicitly opts into this boundary case.
                if os.getenv("MM_INFER_PHASE3_ALLOW_NATIVE_REBUILD") != "1":
                    raise RuntimeError(
                        "Main token requires an unverified Domain prefix rebuild")
                return update, True
            return update, False
        self.rounds.commit(self.adapter._request_id, tuple(committed))
        self.rounds.end_determination(self.adapter._request_id)
        return update, False
