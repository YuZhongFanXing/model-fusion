"""Deterministic CPU implementation of the Phase 3 round algorithm."""

from __future__ import annotations

from mm_infer.observability import latency_trace as latency

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from mm_infer.phase3_validation.adapters import (
    AssignerAdapter,
    CommitterAdapter,
    ModelAdapter,
)
from mm_infer.phase3_validation.types import (
    Beam,
    BeamSnapshot,
    BeamStatus,
    ConversionConfig,
    ConversionResult,
    ConversionTrace,
    MassLedger,
    RoundTrace,
    SparseDistribution,
    SpecialSymbol,
)

StatusResolver = Callable[[Beam], BeamStatus]
_EPSILON = 1e-9
_MASS_CONSERVATION_TOLERANCE = 1e-6


class Phase3Converter:
    """Convert shared domain-token beams into sparse main-token distributions."""

    def __init__(
        self,
        model: ModelAdapter,
        committer: CommitterAdapter,
        assigner: AssignerAdapter,
        config: ConversionConfig | None = None,
        status_resolver: StatusResolver | None = None,
        special_to_main: Mapping[SpecialSymbol, int] | None = None,
    ) -> None:
        if model.model_count not in (1, 2):
            raise ValueError("the offline validator currently supports one or two models")
        if model.model_count != 1 and special_to_main:
            raise ValueError(
                "special_to_main is only valid for single-model generation; "
                "fusion payloads must leave Main special tokens unmodified"
            )
        self.model = model
        self.committer = committer
        self.assigner = assigner
        self.config = config or ConversionConfig()
        self.status_resolver = status_resolver or self._default_status
        self.special_to_main = dict(special_to_main or {})

    @staticmethod
    def root(model_count: int) -> Beam:
        if model_count <= 0:
            raise ValueError("model_count must be positive")
        return Beam(path=(), pending=b"", mass=(1.0,) * model_count)

    def convert(
        self,
        roots: Sequence[Beam] | None = None,
        *,
        context: bytes = b"",
        prefix: bytes = b"",
        capture_visualization: bool = False,
    ) -> ConversionResult:
        """Synchronous drive of convert_gen (verifies inline, in-order)."""
        gen = self.convert_gen(
            roots, context=context, prefix=prefix,
            capture_visualization=capture_visualization,
        )
        try:
            plan = next(gen)
            while True:
                _, _uncached, paths, pools, before_wait = plan
                dists = (
                    self.model.next_distributions(
                        paths, candidate_token_ids=pools,
                        candidate_top_k=self.config.prefix_rescue_top_k)
                    if pools is not None
                    else self.model.next_distributions(paths)
                )
                if before_wait is not None:
                    before_wait()
                plan = gen.send(dists)
        except StopIteration as stop:
            return stop.value

    def convert_gen(
        self,
        roots: Sequence[Beam] | None = None,
        *,
        context: bytes = b"",
        prefix: bytes = b"",
        capture_visualization: bool = False,
    ):
        active = list(
            [self.root(self.model.model_count)] if roots is None else roots
        )
        self._validate_roots(active)
        ledgers = [MassLedger() for _ in range(self.model.model_count)]
        entries: list[dict[int, float]] = [
            {} for _ in range(self.model.model_count)
        ]
        rounds: list[RoundTrace] = []
        total_forwards = 0
        cache_hits = 0
        forward_paths: list[tuple[int, ...]] = []
        forward_groups: list[tuple[tuple[int, ...], ...]] = []
        acceptance_paths: list[tuple[int, ...]] = []

        # Compute prior rejected-width assignments while the next paired
        # verification is in flight; apply their mass in the original order.
        pending_assignment: bool = False
        pending_beams: list[Beam] = []
        pending_round: dict | None = None

        import os as _os
        import time as _tm
        import sys as _sy
        _trace = _os.environ.get("MM_INFER_PHASE3_TRACE_ROWS") == "1"
        _rid = str(getattr(self, "trace_rid", "?"))[-14:]
        for depth in range(1, self.config.max_depth + 1):
            _t0 = _tm.perf_counter()
            if _trace:
                print("ROUND enter d=%d active=%d rid=%s" % (
                    depth, len(active), _rid), file=_sy.stderr, flush=True)
            # Cache and root can mutate during expansion or the next commit; copy
            # only when requested, before any verify/decision changes their state.
            visualization_roots = (
                tuple(self._beam_snapshot(beam, "root") for beam in active)
                if capture_visualization else ()
            )
            acceptance_paths.extend(beam.path for beam in active)
            plan = self._expand_plan(active)
            assignment_rows = None

            def compute_pending_assignment():
                nonlocal assignment_rows
                if assignment_rows is not None:
                    raise RuntimeError("pending assignment already computed")
                assignment_rows = self._assignment_distributions(
                    pending_beams, context, prefix)

            distributions = yield (*plan, compute_pending_assignment if pending_assignment else None)
            if _trace:
                print("ROUND wired d=%d rid=%s ms=%.1f" % (
                    depth, _rid, (_tm.perf_counter() - _t0) * 1e3),
                    file=_sy.stderr, flush=True)
            _tp = _tm.perf_counter()
            candidates, forwards, hits, residual, expanded_paths = self._expand_apply(
                plan, active, distributions)
            if _trace:
                _tn = _tm.perf_counter()
                print("CONV-APPLY d=%d rid=%s ms=%.1f" % (
                    depth, _rid, (_tn - _tp) * 1e3),
                    file=_sy.stderr, flush=True)
                _tp = _tn

            # The preceding round's rejected-width beams no longer affect the
            # tree. Their corpus rollout can therefore overlap this forward,
            # but must be settled before this round reads the mass ledger.
            if pending_assignment:
                if assignment_rows is None:
                    raise RuntimeError("verification driver did not compute pending assignment")
                self._apply_assignments(
                    ledgers,
                    entries,
                    pending_beams,
                    assignment_rows,
                )
                pending_round["ngram_assignments"] = self._trace_assignments(
                    pending_beams, assignment_rows
                )
                self._assert_active_mass(ledgers, active)
                rounds.append(
                    self._round_trace(pending_round, ledgers)
                )
                pending_assignment = False
                pending_beams = []
                pending_round = None
                if _trace:
                    _tn = _tm.perf_counter()
                    print("CONV-ASSIGN d=%d rid=%s ms=%.1f" % (
                        depth, _rid, (_tn - _tp) * 1e3),
                        file=_sy.stderr, flush=True)
                    _tp = _tn

            total_forwards += forwards
            cache_hits += hits
            forward_paths.extend(expanded_paths)
            forward_groups.extend(
                tuple(expanded_paths[index : index + self.config.tree_width])
                for index in range(0, len(expanded_paths), self.config.tree_width)
            )
            n_before = tuple(ledger.remaining for ledger in ledgers)
            dropped_topk_before = tuple(
                ledger.dropped_topk for ledger in ledgers
            )
            dropped_theta_before = tuple(
                ledger.dropped_theta for ledger in ledgers
            )
            for model_index, mass in enumerate(residual):
                self._drop(ledgers[model_index], mass, "dropped_topk")

            selected, tail = self._tail_selection(candidates, n_before)
            for index in tail:
                beam = candidates[index]
                for model_index, mass in enumerate(beam.mass):
                    self._drop(ledgers[model_index], mass, "dropped_theta")

            if _trace:
                _tn = _tm.perf_counter()
                print("CONV-LEDGER d=%d rid=%s ms=%.1f" % (
                    depth, _rid, (_tn - _tp) * 1e3),
                    file=_sy.stderr, flush=True)
            _t1 = _tm.perf_counter()
            unresolved: list[Beam] = []
            committed_count = 0
            impossible_count = 0
            committed_paths: list[tuple[int, ...]] = []
            committed_outcomes: list[
                tuple[tuple[int, ...], int, str, tuple[float, ...]]
            ] = []
            unknown_paths: list[tuple[int, ...]] = []
            impossible_paths: list[tuple[int, ...]] = []
            for index in selected:
                beam = candidates[index]
                if beam.status is BeamStatus.IMPOSSIBLE:
                    impossible_count += 1
                    impossible_paths.append(beam.path)
                    self._settle(ledgers, "impossible", beam.mass)
                    continue
                if beam.terminal_special is not None:
                    if not beam.pending:
                        token_id = self.special_to_main.get(beam.terminal_special)
                        if token_id is None:
                            unknown_paths.append(beam.path)
                            self._settle(ledgers, "unknown", beam.mass)
                        else:
                            committed_count += 1
                            committed_paths.append(beam.path)
                            committed_outcomes.append(
                                (beam.path, token_id, "special_mapping", beam.mass)
                            )
                            self._commit(ledgers, entries, beam.mass, token_id)
                    else:
                        token_id = self.committer.first_token_closed(
                            beam.pending, prefix
                        )
                        if token_id is None:
                            unknown_paths.append(beam.path)
                            self._settle(ledgers, "unknown", beam.mass)
                        else:
                            committed_count += 1
                            committed_paths.append(beam.path)
                            committed_outcomes.append(
                                (beam.path, token_id, "first_token_closed", beam.mass)
                            )
                            self._commit(ledgers, entries, beam.mass, token_id)
                    continue
                token_id = self.committer.first_token(beam.pending, prefix)
                if token_id is not None:
                    committed_count += 1
                    committed_paths.append(beam.path)
                    committed_outcomes.append(
                        (beam.path, token_id, "first_token", beam.mass)
                    )
                    self._commit(ledgers, entries, beam.mass, token_id)
                else:
                    unresolved.append(beam)

            stop = all(
                ledger.active <= self.config.tau + _EPSILON
                for ledger in ledgers
            )
            if stop or depth == self.config.max_depth:
                width: list[Beam] = []
                ngram = unresolved
                width_selected_by_model = tuple(
                    () for _ in range(self.model.model_count)
                )
            else:
                width, ngram, width_selected_by_model = self._width_selection(
                    unresolved, n_before
                )

            if _trace:
                _tn = _tm.perf_counter()
                print("CONV-COMMIT d=%d rid=%s ms=%.1f" % (
                    depth, _rid, (_tn - _tp) * 1e3),
                    file=_sy.stderr, flush=True)
                _tp = _tn
            topk_dropped = tuple(
                ledger.dropped_topk - before
                for ledger, before in zip(ledgers, dropped_topk_before, strict=True)
            )
            theta_dropped = tuple(
                ledger.dropped_theta - before
                for ledger, before in zip(ledgers, dropped_theta_before, strict=True)
            )
            n_after = tuple(ledger.remaining for ledger in ledgers)
            settled_at_decision = tuple(ledger.settled for ledger in ledgers)
            committed_at_decision = tuple(ledger.committed for ledger in ledgers)
            ngram_at_decision = tuple(ledger.ngram for ledger in ledgers)
            impossible_at_decision = tuple(ledger.impossible for ledger in ledgers)
            unknown_at_decision = tuple(ledger.unknown for ledger in ledgers)
            active_at_decision = tuple(ledger.active for ledger in ledgers)
            tau_satisfied = tuple(
                active <= self.config.tau + _EPSILON
                for active in active_at_decision
            )
            termination_reason = (
                "tau"
                if stop
                else "max_depth"
                if depth == self.config.max_depth
                else "continue"
            )

            round_data = dict(
                depth=depth,
                candidate_count=len(candidates),
                tail_count=len(tail),
                committed_count=committed_count,
                impossible_count=impossible_count,
                ngram_count=len(ngram),
                width_count=len(width),
                forward_count=forwards,
                width_paths=tuple(beam.path for beam in width),
                tail_paths=tuple(candidates[index].path for index in tail),
                committed_paths=tuple(committed_paths),
                unknown_paths=tuple(unknown_paths),
                impossible_paths=tuple(impossible_paths),
                ngram_paths=tuple(beam.path for beam in ngram),
                theta=self.config.theta,
                tau=self.config.tau,
                n_before=n_before,
                topk_dropped=topk_dropped,
                theta_dropped=theta_dropped,
                n_after=n_after,
                settled_at_decision=settled_at_decision,
                committed_at_decision=committed_at_decision,
                ngram_at_decision=ngram_at_decision,
                impossible_at_decision=impossible_at_decision,
                unknown_at_decision=unknown_at_decision,
                active_at_decision=active_at_decision,
                tau_satisfied=tau_satisfied,
                termination_reason=termination_reason,
                width_selected_by_model=width_selected_by_model,
                committed_outcomes=tuple(committed_outcomes),
            )

            if capture_visualization:
                dispositions = {candidates[index].path: "theta_tail" for index in tail}
                dispositions.update({path: "committed" for path in committed_paths})
                dispositions.update({path: "unknown" for path in unknown_paths})
                dispositions.update({path: "impossible" for path in impossible_paths})
                dispositions.update({beam.path: "ngram" for beam in ngram})
                dispositions.update({beam.path: "width" for beam in width})
                round_data["visualization_roots"] = visualization_roots
                round_data["visualization_beams"] = tuple(
                    self._beam_snapshot(beam, dispositions[beam.path])
                    for beam in candidates
                )

            active = width
            if ngram and active:
                pending_beams = ngram
                pending_round = round_data
                pending_assignment = True
                continue

            if ngram:
                assignment_rows = self._assignment_distributions(
                    ngram, context, prefix
                )
                self._apply_assignments(
                    ledgers,
                    entries,
                    ngram,
                    assignment_rows,
                )
                round_data["ngram_assignments"] = self._trace_assignments(
                    ngram, assignment_rows
                )
            self._assert_active_mass(ledgers, active)
            rounds.append(self._round_trace(round_data, ledgers))
            if not active:
                break

        output_mass = tuple(
            ledger.committed + ledger.ngram for ledger in ledgers
        )
        conditional_output_mass = tuple(
            mass / max(_EPSILON, 1.0 - ledger.impossible)
            for mass, ledger in zip(output_mass, ledgers, strict=True)
        )
        for model_index, mass in enumerate(conditional_output_mass):
            if mass + _EPSILON < self.config.min_conditional_output_mass:
                raise ValueError(
                    "conditional output mass below threshold for model "
                    f"{model_index}: {mass:.6f} < "
                    f"{self.config.min_conditional_output_mass:.6f}"
                )
        distributions = self._normalize(entries)
        return ConversionResult(
            distributions=distributions,
            ledgers=tuple(replace(ledger) for ledger in ledgers),
            trace=ConversionTrace(
                rounds=tuple(rounds),
                forward_count=total_forwards,
                cache_hits=cache_hits,
                forward_paths=tuple(forward_paths),
                forward_groups=tuple(forward_groups),
                acceptance_paths=tuple(dict.fromkeys(acceptance_paths)),
            ),
            entry_mass=tuple(dict(item) for item in entries),
            output_mass=output_mass,
            conditional_output_mass=conditional_output_mass,
        )

    def _expand_plan(self, beams: Sequence[Beam]) -> tuple:
        """Everything up to (not including) the model verify of this depth."""
        resolver_owner = getattr(self.status_resolver, "__self__", None)
        constraint_resolver = getattr(resolver_owner, "expansion_constraint", None)
        if self.config.prefix_rescue_top_k and constraint_resolver is not None:
            for beam in beams:
                constraint = constraint_resolver(beam)
                if beam.children is not None and beam.expansion_constraint != constraint:
                    beam.children = None
                beam.expansion_constraint = constraint
        uncached = [beam for beam in beams if beam.children is None]
        paths = [beam.path for beam in uncached]
        candidate_pools = None
        if self.config.prefix_rescue_top_k:
            resolver = getattr(resolver_owner, "compatible_token_ids", None)
            if resolver is not None:
                candidate_pools = [resolver(beam) for beam in uncached]
        return ("verify", uncached, paths, candidate_pools)

    def _expand_apply(
        self, plan: tuple, beams: Sequence[Beam], distributions
    ) -> tuple[
        list[Beam], int, int, tuple[float, ...], tuple[tuple[int, ...], ...]
    ]:
        """Beam construction after the verify rows landed (the plan's tail)."""
        _, uncached, paths, candidate_pools = plan
        del paths
        if len(distributions) != len(uncached):
            raise ValueError("model adapter returned the wrong number of rows")
        for beam, row in zip(uncached, distributions, strict=True):
            if len(row) != self.model.model_count:
                raise ValueError("model adapter returned the wrong model count")
            support: set[int] = set()
            for distribution in row:
                ranked = sorted(
                    distribution.items(), key=lambda item: (-item[1], item[0])
                )
                # Candidate-aware adapters already return a bounded union of the
                # global top-k and prefix-compatible rescue candidates. Applying
                # top-k again here would silently discard the rescued low-rank IDs.
                selected = ranked if candidate_pools is not None else ranked[: self.config.top_k]
                support.update(token_id for token_id, _ in selected)
            children = []
            for token_id in sorted(support):
                piece = self.model.token_piece(token_id)
                pending = beam.pending
                terminal = None
                if isinstance(piece, SpecialSymbol):
                    terminal = piece
                    symbols = beam.symbols + (piece,)
                else:
                    pending += piece
                    symbols = beam.symbols + tuple(piece)
                if (
                    __import__("os").environ.get("MM_INFER_PHASE3_TRACE_ROWS") == "1"
                    and token_id in (9370, 5373)
                    and len(beam.path) >= 1
                ):
                    import sys as _sysc
                    _f = [row[index].get(token_id, 0.0) for index in range(self.model.model_count)]
                    _top3 = []
                    for _ix in range(self.model.model_count):
                        _rw = row[_ix] if _ix < len(row) else {}
                        _top3.append(
                            [t for t, _ in sorted(_rw.items(), key=lambda kv: -kv[1])[:4]]
                        )
                    _sysc.stderr.write(
                        f"MINT parent={list(beam.path)} tok={token_id} "
                        f"pmass={[round(v, 6) for v in beam.mass]} "
                        f"factor={[f'{v:.3e}' for v in _f]} "
                        f"rowtop={_top3}\n"
                    )
                child = Beam(
                    path=beam.path + (token_id,),
                    pending=pending,
                    mass=tuple(
                        beam.mass[index] * row[index].get(token_id, 0.0)
                        for index in range(self.model.model_count)
                    ),
                    symbols=symbols,
                    terminal_special=terminal,
                )
                child.status = self.status_resolver(child)
                children.append(child)
            beam.children = tuple(children)

        residual = [0.0] * self.model.model_count
        candidates = []
        for beam in beams:
            children = beam.children or ()
            candidates.extend(children)
            for model_index in range(self.model.model_count):
                represented = sum(child.mass[model_index] for child in children)
                residual[model_index] += max(0.0, beam.mass[model_index] - represented)
        forwards = (
            math.ceil(len(uncached) / self.config.tree_width) if uncached else 0
        )
        return (
            candidates,
            forwards,
            len(beams) - len(uncached),
            tuple(residual),
            tuple(beam.path for beam in uncached),
        )

    def _tail_selection(
        self, candidates: Sequence[Beam], n_before: tuple[float, ...]
    ) -> tuple[list[int], list[int]]:
        keep: set[int] = set()
        for model_index in range(self.model.model_count):
            remaining = sum(beam.mass[model_index] for beam in candidates)
            budget = self.config.theta * n_before[model_index]
            ranked = sorted(
                range(len(candidates)),
                key=lambda index: (
                    -candidates[index].mass[model_index],
                    candidates[index].path,
                ),
            )
            for index in ranked:
                if remaining <= budget + _EPSILON:
                    break
                keep.add(index)
                remaining -= candidates[index].mass[model_index]
        selected = sorted(keep, key=lambda index: candidates[index].path)
        tail = [index for index in range(len(candidates)) if index not in keep]
        return selected, tail

    def _width_selection(
        self, unresolved: Sequence[Beam], n_before: tuple[float, ...]
    ) -> tuple[
        list[Beam], list[Beam], tuple[tuple[tuple[int, ...], ...], ...]
    ]:
        selected: set[int] = set()
        selected_by_model: list[list[tuple[int, ...]]] = [
            [] for _ in range(self.model.model_count)
        ]
        if self.model.model_count == 1:
            phases = ((0, self.config.beam_limit),)
        else:
            phases = (
                (0, self.config.beam_limit // 2),
                (1, self.config.beam_limit),
            )
        for model_index, phase_limit in phases:
            remaining = sum(
                beam.mass[model_index]
                for index, beam in enumerate(unresolved)
                if index not in selected
            )
            budget = self.config.theta * n_before[model_index]
            ranked = sorted(
                (index for index in range(len(unresolved)) if index not in selected),
                key=lambda index: (
                    -unresolved[index].mass[model_index],
                    unresolved[index].path,
                ),
            )
            for index in ranked:
                if len(selected) >= phase_limit or remaining <= budget + _EPSILON:
                    break
                selected.add(index)
                selected_by_model[model_index].append(unresolved[index].path)
                remaining -= unresolved[index].mass[model_index]
        width = [unresolved[index] for index in sorted(selected)]
        ngram = [
            beam for index, beam in enumerate(unresolved) if index not in selected
        ]
        return width, ngram, tuple(tuple(paths) for paths in selected_by_model)

    @latency.boundary("domain.assigner", lambda self, beams, context, prefix:
                      {"request_id": self.model._request_id}
                      if hasattr(self.model, "_request_id") else {})
    def _assignment_distributions(
        self,
        beams: Sequence[Beam],
        context: bytes,
        prefix: bytes,
    ) -> list[Mapping[int, float]]:
        # Budget guard: corpus assignment is pure CPU (design: ~1 ms/beam,
        # hard CPU budget 10 ms/token). A silent stall HERE is the one
        # blocking shape no protocol marker can see (attempt-16: hub went
        # fully silent mid-convert, no wire frame ever sent). >100 ms total
        # or any >50 ms single beam is a budget breach; print the context
        # so the corpus path can be named postmortem.
        import os as _os
        import time as _t
        import sys as _sy
        _budget = _os.environ.get("MM_INFER_PHASE3_TRACE_ROWS") == "1"
        _out = []
        _t_all = _t.perf_counter()
        for _i, _beam in enumerate(beams):
            _t1 = _t.perf_counter()
            _out.append(self._assignment_distribution(_beam, context, prefix))
            _dt = _t.perf_counter() - _t1
            if _budget and _dt > 0.050:
                print("ASSIGN slow beam=%d ms=%.1f ctx=%r pend=%r" % (
                    _i, _dt * 1e3, context[-24:], _beam.pending[:24]),
                    file=_sy.stderr, flush=True)
        _tot = _t.perf_counter() - _t_all
        if _budget and _tot > 0.100 and beams:
            print("ASSIGN burst n=%d total_ms=%.1f ctx=%r" % (
                len(beams), _tot * 1e3, context[-24:]),
                file=_sy.stderr, flush=True)
        return _out

    def _assignment_distribution(
        self,
        beam: Beam,
        context: bytes,
        prefix: bytes,
    ) -> Mapping[int, float]:
        distribution = self.assigner.assign(context, beam.pending, prefix)
        total = sum(distribution.values())
        if (
            not distribution
            or not math.isfinite(total)
            or abs(total - 1.0) > _EPSILON
        ):
            raise ValueError("assigner output must sum to one")
        if any(
            not math.isfinite(probability) or probability < 0.0
            for probability in distribution.values()
        ):
            raise ValueError("assigner output contains a negative probability")
        return distribution

    @staticmethod
    def _trace_assignments(
        beams: Sequence[Beam],
        distributions: Sequence[Mapping[int, float]],
    ) -> tuple[tuple[tuple[int, ...], tuple[tuple[int, float], ...]], ...]:
        return tuple(
            (
                beam.path,
                tuple(
                    sorted(
                        (
                            (int(token_id), float(probability))
                            for token_id, probability in distribution.items()
                        ),
                        key=lambda item: (-item[1], item[0]),
                    )
                ),
            )
            for beam, distribution in zip(beams, distributions, strict=True)
        )

    @staticmethod
    def _apply_assignments(
        ledgers: Sequence[MassLedger],
        entries: Sequence[dict[int, float]],
        beams: Sequence[Beam],
        distributions: Sequence[Mapping[int, float]],
    ) -> None:
        if len(beams) != len(distributions):
            raise ValueError("assigner returned the wrong number of rows")
        for beam, distribution in zip(beams, distributions, strict=True):
            for model_index, mass in enumerate(beam.mass):
                ledgers[model_index].ngram += mass
                for token_id, probability in distribution.items():
                    entries[model_index][token_id] = (
                        entries[model_index].get(token_id, 0.0) + mass * probability
                    )

    @staticmethod
    def _beam_snapshot(beam: Beam, disposition: str) -> BeamSnapshot:
        return BeamSnapshot(
            path=tuple(beam.path), pending=bytes(beam.pending),
            mass=tuple(beam.mass), status=beam.status,
            terminal_special=(beam.terminal_special.name
                              if beam.terminal_special is not None else None),
            disposition=disposition,
        )

    @staticmethod
    def _round_trace(data: Mapping[str, object] | None, ledgers) -> RoundTrace:
        if data is None:
            raise AssertionError("missing deferred round metadata")
        return RoundTrace(
            **data,
            ledgers=tuple(replace(ledger) for ledger in ledgers),
        )

    def _assign(
        self,
        ledgers: Sequence[MassLedger],
        entries: Sequence[dict[int, float]],
        beam: Beam,
        context: bytes,
        prefix: bytes,
    ) -> None:
        self._apply_assignments(
            ledgers,
            entries,
            [beam],
            [self._assignment_distribution(beam, context, prefix)],
        )

    @staticmethod
    def _commit(
        ledgers: Sequence[MassLedger],
        entries: Sequence[dict[int, float]],
        mass: tuple[float, ...],
        token_id: int,
    ) -> None:
        for model_index, value in enumerate(mass):
            ledgers[model_index].committed += value
            entries[model_index][token_id] = (
                entries[model_index].get(token_id, 0.0) + value
            )

    @staticmethod
    def _settle(
        ledgers: Sequence[MassLedger], field: str, mass: tuple[float, ...]
    ) -> None:
        for ledger, value in zip(ledgers, mass, strict=True):
            setattr(ledger, field, getattr(ledger, field) + value)

    @staticmethod
    def _drop(ledger: MassLedger, mass: float, bucket: str) -> None:
        if bucket not in ("dropped_topk", "dropped_theta", "dropped_numeric"):
            raise ValueError(f"unknown dropped-mass bucket: {bucket}")
        ledger.dropped += mass
        setattr(ledger, bucket, getattr(ledger, bucket) + mass)
        ledger.remaining -= mass
        if abs(ledger.remaining) <= _EPSILON:
            ledger.remaining = 0.0

    @staticmethod
    def _normalize(
        entries: Sequence[Mapping[int, float]],
    ) -> tuple[SparseDistribution, ...]:
        token_ids = tuple(sorted({token_id for item in entries for token_id in item}))
        output = []
        for item in entries:
            total = sum(item.values())
            logprobs = tuple(
                math.log(item.get(token_id, 0.0) / total)
                if total > 0.0 and item.get(token_id, 0.0) > 0.0
                else -math.inf
                for token_id in token_ids
            )
            output.append(SparseDistribution(token_ids, logprobs))
        return tuple(output)

    @staticmethod
    def _assert_active_mass(
        ledgers: Sequence[MassLedger], active: Sequence[Beam]
    ) -> None:
        for model_index, ledger in enumerate(ledgers):
            actual = sum(beam.mass[model_index] for beam in active)
            if (
                abs(ledger.active - actual)
                > _MASS_CONSERVATION_TOLERANCE
            ):
                raise AssertionError(
                    f"mass mismatch for model {model_index}: "
                    f"ledger={ledger.active}, beams={actual}"
                )

    def _validate_roots(self, roots: Sequence[Beam]) -> None:
        if not roots:
            raise ValueError("at least one root beam is required")
        for beam in roots:
            if len(beam.mass) != self.model.model_count:
                raise ValueError("root mass dimension does not match model count")
            if any(
                not math.isfinite(mass) or mass < 0.0 for mass in beam.mass
            ):
                raise ValueError("root mass must be finite and non-negative")
        for model_index in range(self.model.model_count):
            total = sum(beam.mass[model_index] for beam in roots)
            if abs(total - 1.0) > _EPSILON:
                raise ValueError(f"root mass for model {model_index} sums to {total}")

    @staticmethod
    def _default_status(beam: Beam) -> BeamStatus:
        return BeamStatus.PENDING
