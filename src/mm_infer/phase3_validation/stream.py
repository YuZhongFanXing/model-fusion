"""Cross-main-token state and canonical domain-token tree re-rooting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from mm_infer.observability import latency_trace as latency

from mm_infer.phase3_validation.adapters import CommitterAdapter, ModelAdapter
from mm_infer.phase3_validation.types import (
    Beam,
    BeamStatus,
    SpecialSymbol,
    Symbol,
    TokenPiece,
)


@dataclass(frozen=True)
class StreamUpdate:
    committed_domain_tokens: tuple[int, ...]
    rebuilt: bool
    rebuild_events: int
    invalidated_cached_nodes: int


class _DroppedSpecialSymbol(SpecialSymbol):
    """A configured omission, kept distinct from a mapped Domain symbol."""


class Phase3StreamState:
    """Maintain one conversion tree while main tokens advance."""

    def __init__(
        self,
        model: ModelAdapter,
        domain_committer: CommitterAdapter,
        *,
        special_to_domain: Mapping[SpecialSymbol, int] | None = None,
        initial_history: bytes = b"",
        fixed_token_boundary: bool = False,
        special_mapping: Mapping[SpecialSymbol, SpecialSymbol | tuple[TokenPiece, ...] | None] | None = None,
    ) -> None:
        self.model = model
        self.domain_committer = domain_committer
        self.special_to_domain = dict(special_to_domain or {})
        self.special_mapping = dict(special_mapping) if special_mapping is not None else None
        self.domain_prefix: tuple[int, ...] = ()
        # A fixed model-token boundary must not retokenize the prompt tail.  Start a
        # fresh canonical segment there, then retain that segment so byte-level BPE
        # tokens ending inside a UTF-8 character can still be decoded on the next
        # commit.
        self.domain_history = b"" if fixed_token_boundary else initial_history
        self.fixed_token_boundary = fixed_token_boundary
        self.committed_symbols: tuple[Symbol, ...] = ()
        self.root = self._new_root()
        self.rebuild_count = 0
        self.invalidated_cached_nodes = 0

    def roots(self) -> list[Beam]:
        self.mark_tree()
        return [self.root]

    def compatible_token_ids(self, beam: Beam) -> tuple[int, ...]:
        """Return model tokens that can still match the observed Main prefix."""
        status, _ = self._classify(beam.symbols)
        if status is not BeamStatus.SELECTED:
            return ()
        remaining = self.committed_symbols[len(beam.symbols) :]
        if not remaining:
            return ()
        pieces = getattr(self.model, "token_pieces", None)
        if pieces is None:
            return ()
        first = remaining[0]
        if isinstance(first, SpecialSymbol):
            specials = getattr(self.model, "special_tokens", {})
            return tuple(
                sorted(token_id for token_id, name in specials.items() if name == first.name)
            )
        expected = bytes(symbol for symbol in remaining if isinstance(symbol, int))
        output = []
        for token_id, piece in pieces.items():
            overlap = min(len(piece), len(expected))
            if overlap and piece[:overlap] == expected[:overlap]:
                output.append(int(token_id))
        return tuple(sorted(output))

    def expansion_constraint(self, beam: Beam) -> tuple[Symbol, ...]:
        """Cache key for candidate selection under the observed Main prefix."""
        status, _ = self._classify(beam.symbols)
        if status is not BeamStatus.SELECTED:
            return ()
        return self.committed_symbols[len(beam.symbols) :]

    @latency.cpu_boundary("stream.append_main")
    def append_main(self, piece: TokenPiece) -> StreamUpdate:
        if isinstance(piece, SpecialSymbol):
            if self.special_mapping is not None:
                if piece in self.special_mapping:
                    piece = self.special_mapping[piece] or _DroppedSpecialSymbol(piece.name)
                elif piece not in self.special_to_domain:
                    raise ValueError(f'unmapped Main special token: {piece!r}')
            if isinstance(piece, tuple):
                for projected in piece:
                    self.committed_symbols += (projected,) if isinstance(projected, SpecialSymbol) else tuple(projected)
            else:
                self.committed_symbols += (piece,)
        else:
            self.committed_symbols += tuple(piece)
        return self.synchronize()

    def synchronize(self) -> StreamUpdate:
        committed = []
        rebuild_count_before = self.rebuild_count
        invalidated_before = self.invalidated_cached_nodes
        while self.committed_symbols:
            first = self.committed_symbols[0]
            if isinstance(first, SpecialSymbol) and (first not in self.special_to_domain or isinstance(first, _DroppedSpecialSymbol)):
                self._consume_piece(first)
                self.domain_history = b""
                self._rebuild()
                continue
            token_id = self._next_domain_token()
            if token_id is None:
                break
            child = self._find_child(token_id)
            if child is None:
                piece = self.model.token_piece(token_id)
                if not self._piece_matches_committed(piece):
                    raise AssertionError(
                        "domain committer returned a token outside committed symbols"
                    )
                self._consume_piece(piece)
                self.domain_prefix += (token_id,)
                if isinstance(piece, bytes):
                    self.domain_history += piece
                else:
                    self.domain_history = b""
                self._rebuild()
                committed.append(token_id)
                continue
            piece = self.model.token_piece(token_id)
            if not self._piece_matches_committed(piece):
                raise AssertionError(
                    "domain committer returned a token outside committed symbols"
                )
            self._consume_piece(piece)
            self.domain_prefix += (token_id,)
            if isinstance(piece, bytes):
                self.domain_history += piece
            else:
                self.domain_history = b""
            if any(value <= 0.0 for value in child.mass):
                self._rebuild()
            else:
                self.root = self._rebase(child)
            committed.append(token_id)
        if committed:
            advance_prefix = getattr(self.model, "advance_prefix", None)
            if advance_prefix is not None:
                advance_prefix(committed)
        self.mark_tree()
        rebuild_events = self.rebuild_count - rebuild_count_before
        return StreamUpdate(
            committed_domain_tokens=tuple(committed),
            rebuilt=rebuild_events > 0,
            rebuild_events=rebuild_events,
            invalidated_cached_nodes=(
                self.invalidated_cached_nodes - invalidated_before
            ),
        )

    def resolve_status(self, beam: Beam) -> BeamStatus:
        status, pending = self._classify(beam.symbols)
        beam.status = status
        beam.pending = pending
        if status is BeamStatus.IMPOSSIBLE and beam.children is not None:
            self.invalidated_cached_nodes += self._descendant_count(beam)
            beam.children = None
        return status

    @latency.cpu_boundary("stream.mark_tree")
    def mark_tree(self) -> None:
        stack = [self.root]
        while stack:
            beam = stack.pop()
            status = self.resolve_status(beam)
            if status is not BeamStatus.IMPOSSIBLE and beam.children:
                stack.extend(beam.children)

    @latency.cpu_boundary("stream.next_domain_token")
    def _next_domain_token(self) -> int | None:
        first = self.committed_symbols[0]
        if isinstance(first, SpecialSymbol):
            return self.special_to_domain.get(first)
        leading_bytes = []
        for symbol in self.committed_symbols:
            if not isinstance(symbol, int):
                break
            leading_bytes.append(symbol)
        data = bytes(leading_bytes)
        prefix_fn = getattr(self.domain_committer, "pretoken_tail", None)
        prefix = prefix_fn(self.domain_history) if prefix_fn is not None else b""
        if len(leading_bytes) < len(self.committed_symbols):
            return self.domain_committer.first_token_closed(data, prefix)
        return self.domain_committer.first_token(data, prefix)

    def _find_child(self, token_id: int) -> Beam | None:
        expected_path = self.root.path + (token_id,)
        for child in self.root.children or ():
            if child.path == expected_path:
                return child
        return None

    def _piece_matches_committed(self, piece: TokenPiece) -> bool:
        if isinstance(piece, SpecialSymbol):
            return self.committed_symbols[:1] == (piece,)
        return self.committed_symbols[: len(piece)] == tuple(piece)

    def _consume_piece(self, piece: TokenPiece) -> None:
        count = 1 if isinstance(piece, SpecialSymbol) else len(piece)
        self.committed_symbols = self.committed_symbols[count:]

    @latency.cpu_boundary("stream.rebase")
    def _rebase(self, selected: Beam) -> Beam:
        base_symbols = selected.symbols
        denominators = selected.mass

        def clone(beam: Beam, *, root: bool = False) -> Beam:
            children = tuple(clone(child) for child in beam.children or ())
            return Beam(
                path=beam.path,
                pending=b"",
                mass=(
                    (1.0,) * self.model.model_count
                    if root
                    else tuple(
                        beam.mass[index] / denominators[index]
                        for index in range(self.model.model_count)
                    )
                ),
                symbols=beam.symbols[len(base_symbols) :],
                status=BeamStatus.PENDING,
                terminal_special=None if root else beam.terminal_special,
                children=children or None,
                expansion_constraint=beam.expansion_constraint,
            )

        return clone(selected, root=True)

    @latency.cpu_boundary("stream.rebuild")
    def _rebuild(self) -> None:
        if self.root.children:
            self.invalidated_cached_nodes += self._descendant_count(self.root)
        self.rebuild_count += 1
        self.root = self._new_root()

    def _new_root(self) -> Beam:
        return Beam(
            path=self.domain_prefix,
            pending=b"",
            mass=(1.0,) * self.model.model_count,
            symbols=(),
            status=BeamStatus.SELECTED,
        )

    def _classify(self, symbols: tuple[Symbol, ...]) -> tuple[BeamStatus, bytes]:
        overlap = min(len(symbols), len(self.committed_symbols))
        if symbols[:overlap] != self.committed_symbols[:overlap]:
            return BeamStatus.IMPOSSIBLE, b""
        if len(symbols) <= len(self.committed_symbols):
            return BeamStatus.SELECTED, b""
        surplus = symbols[len(self.committed_symbols) :]
        pending = bytes(symbol for symbol in surplus if isinstance(symbol, int))
        return BeamStatus.PENDING, pending

    @staticmethod
    @latency.cpu_boundary("stream.descendant_count")
    def _descendant_count(beam: Beam) -> int:
        count = 0
        stack = list(beam.children or ())
        while stack:
            node = stack.pop()
            count += 1
            stack.extend(node.children or ())
        return count
