"""Teacher-forced text replay and metrics for the Phase 3 converter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Mapping, Sequence

from mm_infer.phase3_validation.converter import Phase3Converter
from mm_infer.phase3_validation.stream import Phase3StreamState
from mm_infer.phase3_validation.types import SpecialSymbol, TokenPiece


@dataclass(frozen=True)
class ReplayStep:
    main_token_id: int
    reconstructed: bool
    top1: bool
    probability: float
    logical_forwards: int
    model_forward_calls: int
    model_forward_seconds: float
    cache_hits: int
    rebuilt: bool
    rebuild_events: int
    committed_domain_tokens: tuple[int, ...]
    committed: float
    ngram: float
    dropped: float
    dropped_topk: float
    dropped_theta: float
    impossible: float
    unknown: float
    output_mass: float
    conditional_output_mass: float
    fallback_used: bool
    primary_conditional_output_mass: float
    scored: bool
    forward_rows: int
    wasted_forward_rows: int
    wasted_forwards: int
    round_depth: int
    reached_max_depth: bool
    committer_calls: int
    committer_seconds: float
    assigner_calls: int
    assigner_seconds: float


@dataclass(frozen=True)
class ReplayResult:
    termination_reason: str
    token_count: int
    reconstructed_count: int
    top1_count: int
    zero_forward_count: int
    logical_forwards: int
    model_forward_calls: int
    model_forward_rows: int
    model_forward_seconds: float
    forward_seconds_p50: float
    forward_seconds_p90: float
    forward_seconds_p99: float
    cache_hits: int
    rebuild_step_count: int
    rebuild_count: int
    committed_domain_token_count: int
    mean_committed: float
    mean_ngram: float
    mean_dropped: float
    mean_dropped_topk: float
    mean_dropped_theta: float
    mean_impossible: float
    mean_unknown: float
    mean_output_mass: float
    mean_conditional_output_mass: float
    min_conditional_output_mass: float
    conditional_output_mass_p10: float
    conditional_output_mass_p50: float
    conditional_output_mass_p90: float
    conditional_output_mass_below: Mapping[str, int]
    first_below_conditional_output_mass: Mapping[str, int | None]
    fallback_count: int
    scored_token_count: int
    zero_probability_token_count: int
    cross_entropy: float
    covered_token_cross_entropy: float
    logical_forward_rows: int
    wasted_forward_rows: int
    wasted_forwards: int
    mean_assigner_output_share: float
    aggregate_assigner_output_share: float
    max_depth_step_count: int
    round_depth_histogram: Mapping[str, int]
    committer_calls: int
    assigner_calls: int
    committer_seconds: float
    assigner_seconds: float
    committer_seconds_p50: float
    committer_seconds_p90: float
    committer_seconds_p99: float
    assigner_seconds_p50: float
    assigner_seconds_p90: float
    assigner_seconds_p99: float
    cpu_seconds_p50: float
    cpu_seconds_p90: float
    cpu_seconds_p99: float
    steps: tuple[ReplayStep, ...]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["reconstruction_rate"] = (
            self.reconstructed_count / self.token_count if self.token_count else 0.0
        )
        data["top1_rate"] = self.top1_count / self.token_count if self.token_count else 0.0
        scored_reconstructed = self.scored_token_count - self.zero_probability_token_count
        data["scored_reconstructed_count"] = scored_reconstructed
        data["scored_reconstruction_rate"] = (
            scored_reconstructed / self.scored_token_count
            if self.scored_token_count
            else 0.0
        )
        data["zero_forward_rate"] = (
            self.zero_forward_count / self.token_count if self.token_count else 0.0
        )
        data["logical_forwards_per_main_token"] = (
            self.logical_forwards / self.token_count if self.token_count else 0.0
        )
        data["model_forward_calls_per_main_token"] = (
            self.model_forward_calls / self.token_count if self.token_count else 0.0
        )
        data["committed_domain_tokens_per_main_token"] = (
            self.committed_domain_token_count / self.token_count
            if self.token_count
            else 0.0
        )
        data["main_tokens_per_committed_domain_token"] = (
            self.token_count / self.committed_domain_token_count
            if self.committed_domain_token_count
            else 0.0
        )
        data["wasted_forward_row_rate"] = (
            self.wasted_forward_rows / self.logical_forward_rows
            if self.logical_forward_rows
            else 0.0
        )
        data["wasted_forward_rate"] = (
            self.wasted_forwards / self.logical_forwards
            if self.logical_forwards
            else 0.0
        )
        data["highest_assigner_mass_steps"] = [
            {
                "step": index,
                "main_token_id": step.main_token_id,
                "assigner_mass": step.ngram,
            }
            for index, step in sorted(
                enumerate(self.steps, 1), key=lambda item: item[1].ngram, reverse=True
            )[:10]
            if step.ngram > 0.0
        ]
        data["highest_cpu_steps"] = [
            {
                "step": index,
                "main_token_id": step.main_token_id,
                "committer_calls": step.committer_calls,
                "committer_seconds": step.committer_seconds,
                "assigner_calls": step.assigner_calls,
                "assigner_seconds": step.assigner_seconds,
                "cpu_seconds": step.committer_seconds + step.assigner_seconds,
            }
            for index, step in sorted(
                enumerate(self.steps, 1),
                key=lambda item: (
                    item[1].committer_seconds + item[1].assigner_seconds
                ),
                reverse=True,
            )[:10]
        ]
        data["highest_forward_steps"] = [
            {
                "step": index,
                "main_token_id": step.main_token_id,
                "logical_forwards": step.logical_forwards,
                "forward_rows": step.forward_rows,
                "round_depth": step.round_depth,
            }
            for index, step in sorted(
                enumerate(self.steps, 1),
                key=lambda item: (item[1].logical_forwards, item[1].forward_rows),
                reverse=True,
            )[:10]
        ]
        data["zero_probability_steps"] = [
            {
                "step": index,
                "main_token_id": step.main_token_id,
                "dropped_topk": step.dropped_topk,
                "dropped_theta": step.dropped_theta,
                "impossible": step.impossible,
                "unknown": step.unknown,
                "ngram": step.ngram,
                "output_mass": step.output_mass,
            }
            for index, step in enumerate(self.steps, 1)
            if step.scored and step.probability <= 0.0
        ]
        return data


def replay_main_tokens(
    converter: Phase3Converter,
    stream: Phase3StreamState,
    main_tokens: Sequence[tuple[int, TokenPiece]],
    *,
    initial_context: bytes = b"",
    fixed_main_boundary: bool = False,
) -> ReplayResult:
    history = initial_context
    # Anchor the generated segment at the already-materialized KV boundary without
    # allowing the prompt tail to merge back into the first generated token.
    boundary_history = b"" if fixed_main_boundary else history
    steps = []
    calls_before_all = getattr(converter.model, "forward_calls", 0)
    rows_before_all = getattr(converter.model, "forward_rows", 0)
    seconds_before_all = getattr(converter.model, "forward_seconds", 0.0)

    for token_id, piece in main_tokens:
        cpu_before = _cpu_counters(converter, stream)
        calls_before = getattr(converter.model, "forward_calls", 0)
        seconds_before = getattr(converter.model, "forward_seconds", 0.0)
        prefix_fn = getattr(converter.committer, "pretoken_tail", None)
        prefix = prefix_fn(boundary_history) if prefix_fn is not None else b""
        result = converter.convert(stream.roots(), context=history, prefix=prefix)
        distribution = result.distributions[0]
        probabilities = {
            candidate: math.exp(logprob)
            for candidate, logprob in zip(
                distribution.token_ids, distribution.logprobs, strict=True
            )
            if math.isfinite(logprob)
        }
        probability = probabilities.get(token_id, 0.0)
        top1 = bool(probabilities) and token_id == max(
            probabilities, key=probabilities.get
        )
        forward_root = stream.domain_prefix
        committed_symbols = stream.committed_symbols + _piece_symbols(piece)
        update = stream.append_main(piece)
        wasted_rows = _wasted_forward_rows(
            result.trace.forward_paths,
            forward_root,
            committed_symbols,
            converter.model,
        )
        wasted_forwards = _wasted_forward_groups(
            result.trace.forward_groups,
            forward_root,
            committed_symbols,
            converter.model,
        )
        if isinstance(piece, bytes):
            history += piece
            boundary_history += piece
        ledger = result.ledgers[0]
        calls_after = getattr(converter.model, "forward_calls", 0)
        cpu_after = _cpu_counters(converter, stream)
        steps.append(
            ReplayStep(
                main_token_id=token_id,
                reconstructed=probability > 0.0,
                top1=top1,
                probability=probability,
                logical_forwards=result.trace.forward_count,
                model_forward_calls=calls_after - calls_before,
                model_forward_seconds=(
                    getattr(converter.model, "forward_seconds", 0.0) - seconds_before
                ),
                cache_hits=result.trace.cache_hits,
                rebuilt=update.rebuilt,
                rebuild_events=update.rebuild_events,
                committed_domain_tokens=update.committed_domain_tokens,
                committed=ledger.committed,
                ngram=ledger.ngram,
                dropped=ledger.dropped,
                dropped_topk=ledger.dropped_topk,
                dropped_theta=ledger.dropped_theta,
                impossible=ledger.impossible,
                unknown=ledger.unknown,
                output_mass=result.output_mass[0],
                conditional_output_mass=result.conditional_output_mass[0],
                fallback_used=False,
                primary_conditional_output_mass=result.conditional_output_mass[0],
                scored=not isinstance(piece, SpecialSymbol),
                forward_rows=len(result.trace.forward_paths),
                wasted_forward_rows=wasted_rows,
                wasted_forwards=wasted_forwards,
                round_depth=len(result.trace.rounds),
                reached_max_depth=(
                    len(result.trace.rounds) == converter.config.max_depth
                ),
                committer_calls=cpu_after[0] - cpu_before[0],
                committer_seconds=cpu_after[1] - cpu_before[1],
                assigner_calls=cpu_after[2] - cpu_before[2],
                assigner_seconds=cpu_after[3] - cpu_before[3],
            )
        )

    return _summarize(
        converter,
        steps,
        calls_before_all,
        rows_before_all,
        seconds_before_all,
        termination_reason="completed_input",
    )


def generate_top1_main_tokens(
    converter: Phase3Converter,
    stream: Phase3StreamState,
    main_token_pieces: Mapping[int, TokenPiece],
    *,
    max_tokens: int,
    initial_context: bytes = b"",
    fallback_converter: Phase3Converter | None = None,
    fallback_threshold: float = 0.0,
    retry_empty_candidates: bool = True,
    min_final_conditional_output_mass: float = 0.0,
    sampling_seed: int | None = None,
    sampling_temperature: float = 0.0,
    termination_diagnostics: dict | None = None,
) -> tuple[ReplayResult, tuple[int, ...], bytes]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not 0.0 <= fallback_threshold <= 1.0:
        raise ValueError("fallback_threshold must be in [0, 1]")
    if not 0.0 <= min_final_conditional_output_mass <= 1.0:
        raise ValueError("min_final_conditional_output_mass must be in [0, 1]")
    if not math.isfinite(sampling_temperature) or sampling_temperature < 0.0:
        raise ValueError("sampling_temperature must be finite and non-negative")
    if fallback_converter is not None and fallback_converter.model is not converter.model:
        raise ValueError("primary and fallback converters must share one model adapter")
    history = initial_context
    generated = []
    steps = []
    calls_before_all = getattr(converter.model, "forward_calls", 0)
    rows_before_all = getattr(converter.model, "forward_rows", 0)
    seconds_before_all = getattr(converter.model, "forward_seconds", 0.0)
    termination_reason = "max_tokens"
    rng = random.Random(sampling_seed)

    for _ in range(max_tokens):
        cpu_before = _cpu_counters(converter, stream)
        calls_before = getattr(converter.model, "forward_calls", 0)
        seconds_before = getattr(converter.model, "forward_seconds", 0.0)
        prefix_fn = getattr(converter.committer, "pretoken_tail", None)
        prefix = prefix_fn(history) if prefix_fn is not None else b""
        result = converter.convert(stream.roots(), context=history, prefix=prefix)
        primary_result = result
        forward_paths = list(result.trace.forward_paths)
        forward_groups = list(result.trace.forward_groups)
        fallback_used = False
        logical_forwards = result.trace.forward_count
        cache_hits = result.trace.cache_hits
        primary_has_candidates = _has_candidates(result.distributions[0])
        if fallback_converter is not None and (
            result.conditional_output_mass[0] < fallback_threshold
            or (retry_empty_candidates and not primary_has_candidates)
        ):
            retry_root = fallback_converter.root(converter.model.model_count)
            retry_root.path = stream.domain_prefix
            result = fallback_converter.convert(
                [retry_root], context=history, prefix=prefix
            )
            forward_paths.extend(result.trace.forward_paths)
            forward_groups.extend(result.trace.forward_groups)
            stream.root = retry_root
            fallback_used = True
            logical_forwards += result.trace.forward_count
            cache_hits += result.trace.cache_hits
        if result.conditional_output_mass[0] < min_final_conditional_output_mass:
            raise ValueError(
                "conditional output mass below final threshold after fallback: "
                f"{result.conditional_output_mass[0]:.6f} < "
                f"{min_final_conditional_output_mass:.6f}"
            )
        distribution = result.distributions[0]
        candidates = [
            (logprob, token_id)
            for token_id, logprob in zip(
                distribution.token_ids, distribution.logprobs, strict=True
            )
            if math.isfinite(logprob)
        ]
        if not candidates:
            termination_reason = "empty_candidates"
            if termination_diagnostics is not None:
                termination_diagnostics.update(
                    {
                        "reason": termination_reason,
                        "step": len(generated) + 1,
                        "logical_forwards": logical_forwards,
                        "forward_paths": [list(path) for path in forward_paths],
                        "rounds": [asdict(round_trace) for round_trace in result.trace.rounds],
                        "entry_mass": [dict(item) for item in result.entry_mass],
                        "output_mass": list(result.output_mass),
                        "conditional_output_mass": list(
                            result.conditional_output_mass
                        ),
                        "ledgers": [asdict(ledger) for ledger in result.ledgers],
                    }
                )
            break
        top_logprob, top_token_id = max(candidates)
        if sampling_temperature > 0.0:
            ordered = sorted(candidates, key=lambda item: item[1])
            scaled = [item[0] / sampling_temperature for item in ordered]
            offset = max(scaled)
            weights = [math.exp(value - offset) for value in scaled]
            selected_index = rng.choices(range(len(ordered)), weights=weights, k=1)[0]
            logprob, token_id = ordered[selected_index]
        else:
            logprob, token_id = top_logprob, top_token_id
        try:
            piece = main_token_pieces[token_id]
        except KeyError as exc:
            raise ValueError(
                f"top-1 Main token {token_id} has no byte or special mapping"
            ) from exc
        forward_root = stream.domain_prefix
        committed_symbols = stream.committed_symbols + _piece_symbols(piece)
        update = stream.append_main(piece)
        wasted_rows = _wasted_forward_rows(
            forward_paths,
            forward_root,
            committed_symbols,
            converter.model,
        )
        wasted_forwards = _wasted_forward_groups(
            forward_groups,
            forward_root,
            committed_symbols,
            converter.model,
        )
        generated.append(token_id)
        terminal = isinstance(piece, SpecialSymbol)
        if not terminal:
            history += piece
        ledger = result.ledgers[0]
        calls_after = getattr(converter.model, "forward_calls", 0)
        cpu_after = _cpu_counters(converter, stream)
        steps.append(
            ReplayStep(
                main_token_id=token_id,
                reconstructed=True,
                top1=token_id == top_token_id,
                probability=math.exp(logprob),
                logical_forwards=logical_forwards,
                model_forward_calls=calls_after - calls_before,
                model_forward_seconds=(
                    getattr(converter.model, "forward_seconds", 0.0) - seconds_before
                ),
                cache_hits=cache_hits,
                rebuilt=update.rebuilt,
                rebuild_events=update.rebuild_events,
                committed_domain_tokens=update.committed_domain_tokens,
                committed=ledger.committed,
                ngram=ledger.ngram,
                dropped=ledger.dropped,
                dropped_topk=ledger.dropped_topk,
                dropped_theta=ledger.dropped_theta,
                impossible=ledger.impossible,
                unknown=ledger.unknown,
                output_mass=result.output_mass[0],
                conditional_output_mass=result.conditional_output_mass[0],
                fallback_used=fallback_used,
                primary_conditional_output_mass=(
                    primary_result.conditional_output_mass[0]
                ),
                scored=not terminal,
                forward_rows=len(forward_paths),
                wasted_forward_rows=wasted_rows,
                wasted_forwards=wasted_forwards,
                round_depth=len(result.trace.rounds),
                reached_max_depth=(
                    len(result.trace.rounds) == result.trace.rounds[-1].depth
                    and result.trace.rounds[-1].depth
                    == (fallback_converter or converter).config.max_depth
                ) if result.trace.rounds else False,
                committer_calls=cpu_after[0] - cpu_before[0],
                committer_seconds=cpu_after[1] - cpu_before[1],
                assigner_calls=cpu_after[2] - cpu_before[2],
                assigner_seconds=cpu_after[3] - cpu_before[3],
            )
        )
        if terminal:
            termination_reason = "special_token"
            break
    summary = _summarize(
        converter,
        steps,
        calls_before_all,
        rows_before_all,
        seconds_before_all,
        termination_reason=termination_reason,
    )
    return summary, tuple(generated), history[len(initial_context) :]


def _has_candidates(distribution) -> bool:
    return any(math.isfinite(logprob) for logprob in distribution.logprobs)


def _piece_symbols(piece: TokenPiece) -> tuple[int | SpecialSymbol, ...]:
    return tuple(piece) if isinstance(piece, bytes) else (piece,)


def _forward_path_matches(
    path: tuple[int, ...],
    root_prefix: tuple[int, ...],
    committed_symbols: tuple[int | SpecialSymbol, ...],
    model,
) -> bool:
    if path[: len(root_prefix)] != root_prefix:
        return False
    path_symbols = []
    for token_id in path[len(root_prefix) :]:
        path_symbols.extend(_piece_symbols(model.token_piece(token_id)))
    overlap = min(len(path_symbols), len(committed_symbols))
    return tuple(path_symbols[:overlap]) == committed_symbols[:overlap]


def _wasted_forward_rows(
    paths: Sequence[tuple[int, ...]],
    root_prefix: tuple[int, ...],
    committed_symbols: tuple[int | SpecialSymbol, ...],
    model,
) -> int:
    def comparable(path: tuple[int, ...]) -> bool:
        return _forward_path_matches(
            path, root_prefix, committed_symbols, model
        )

    return sum(not comparable(path) for path in paths)


def _wasted_forward_groups(
    groups,
    root_prefix,
    committed_symbols,
    model,
):
    def comparable(path):
        return _forward_path_matches(
            path, root_prefix, committed_symbols, model
        )

    return sum(not any(comparable(path) for path in group) for group in groups)


def _cpu_counters(converter, stream):
    committers = {id(converter.committer): converter.committer}
    committers[id(stream.domain_committer)] = stream.domain_committer
    return (
        sum(getattr(item, "call_count", 0) for item in committers.values()),
        sum(getattr(item, "elapsed_seconds", 0.0) for item in committers.values()),
        getattr(converter.assigner, "call_count", 0),
        getattr(converter.assigner, "elapsed_seconds", 0.0),
    )


def _summarize(
    converter,
    steps,
    calls_before_all,
    rows_before_all,
    seconds_before_all,
    *,
    termination_reason,
):
    count = len(steps)
    mean = lambda field: sum(getattr(step, field) for step in steps) / count if count else 0.0
    def percentile(values, quantile):
        if not values:
            return 0.0
        ordered = sorted(values)
        return ordered[math.ceil(quantile * len(ordered)) - 1]

    forward_times = [step.model_forward_seconds for step in steps]
    cpu_times = [step.committer_seconds + step.assigner_seconds for step in steps]
    committer_times = [step.committer_seconds for step in steps]
    assigner_times = [step.assigner_seconds for step in steps]
    conditional_masses = [step.conditional_output_mass for step in steps]
    scored = [step for step in steps if step.scored]
    zero_probability_count = sum(step.probability <= 0.0 for step in scored)
    cross_entropy = (
        math.inf
        if zero_probability_count
        else (
            sum(-math.log(step.probability) for step in scored) / len(scored)
            if scored
            else 0.0
        )
    )
    covered = [step for step in scored if step.probability > 0.0]
    covered_cross_entropy = (
        sum(-math.log(step.probability) for step in covered) / len(covered)
        if covered
        else math.inf
    )
    thresholds = (0.5, 0.6, 0.7, 0.8)
    below = {
        f"{threshold:.1f}": sum(mass < threshold for mass in conditional_masses)
        for threshold in thresholds
    }
    first_below = {
        f"{threshold:.1f}": next(
            (
                index
                for index, mass in enumerate(conditional_masses, 1)
                if mass < threshold
            ),
            None,
        )
        for threshold in thresholds
    }
    return ReplayResult(
        termination_reason=termination_reason,
        token_count=count,
        reconstructed_count=sum(step.reconstructed for step in steps),
        top1_count=sum(step.top1 for step in steps),
        zero_forward_count=sum(step.model_forward_calls == 0 for step in steps),
        logical_forwards=sum(step.logical_forwards for step in steps),
        model_forward_calls=getattr(converter.model, "forward_calls", 0) - calls_before_all,
        model_forward_rows=getattr(converter.model, "forward_rows", 0) - rows_before_all,
        model_forward_seconds=getattr(converter.model, "forward_seconds", 0.0) - seconds_before_all,
        forward_seconds_p50=percentile(forward_times, 0.50),
        forward_seconds_p90=percentile(forward_times, 0.90),
        forward_seconds_p99=percentile(forward_times, 0.99),
        cache_hits=sum(step.cache_hits for step in steps),
        rebuild_step_count=sum(step.rebuilt for step in steps),
        rebuild_count=sum(step.rebuild_events for step in steps),
        committed_domain_token_count=sum(
            len(step.committed_domain_tokens) for step in steps
        ),
        mean_committed=mean("committed"),
        mean_ngram=mean("ngram"),
        mean_dropped=mean("dropped"),
        mean_dropped_topk=mean("dropped_topk"),
        mean_dropped_theta=mean("dropped_theta"),
        mean_impossible=mean("impossible"),
        mean_unknown=mean("unknown"),
        mean_output_mass=mean("output_mass"),
        mean_conditional_output_mass=mean("conditional_output_mass"),
        min_conditional_output_mass=min(conditional_masses, default=0.0),
        conditional_output_mass_p10=percentile(conditional_masses, 0.10),
        conditional_output_mass_p50=percentile(conditional_masses, 0.50),
        conditional_output_mass_p90=percentile(conditional_masses, 0.90),
        conditional_output_mass_below=below,
        first_below_conditional_output_mass=first_below,
        fallback_count=sum(step.fallback_used for step in steps),
        scored_token_count=len(scored),
        zero_probability_token_count=zero_probability_count,
        cross_entropy=cross_entropy,
        covered_token_cross_entropy=covered_cross_entropy,
        logical_forward_rows=sum(step.forward_rows for step in steps),
        wasted_forward_rows=sum(step.wasted_forward_rows for step in steps),
        wasted_forwards=sum(step.wasted_forwards for step in steps),
        mean_assigner_output_share=(
            sum(
                step.ngram / step.output_mass if step.output_mass else 0.0
                for step in steps
            ) / count if count else 0.0
        ),
        aggregate_assigner_output_share=(
            sum(step.ngram for step in steps)
            / max(1e-300, sum(step.output_mass for step in steps))
            if count
            else 0.0
        ),
        max_depth_step_count=sum(step.reached_max_depth for step in steps),
        round_depth_histogram={
            str(depth): sum(step.round_depth == depth for step in steps)
            for depth in sorted({step.round_depth for step in steps})
        },
        committer_calls=sum(step.committer_calls for step in steps),
        assigner_calls=sum(step.assigner_calls for step in steps),
        committer_seconds=sum(step.committer_seconds for step in steps),
        assigner_seconds=sum(step.assigner_seconds for step in steps),
        committer_seconds_p50=percentile(committer_times, 0.50),
        committer_seconds_p90=percentile(committer_times, 0.90),
        committer_seconds_p99=percentile(committer_times, 0.99),
        assigner_seconds_p50=percentile(assigner_times, 0.50),
        assigner_seconds_p90=percentile(assigner_times, 0.90),
        assigner_seconds_p99=percentile(assigner_times, 0.99),
        cpu_seconds_p50=percentile(cpu_times, 0.50),
        cpu_seconds_p90=percentile(cpu_times, 0.90),
        cpu_seconds_p99=percentile(cpu_times, 0.99),
        steps=tuple(steps),
    )
