from __future__ import annotations

from mm_infer.grpc.generated import domain_data_plane_pb2 as dpb

from mm_infer.protocol import (
    CanonicalIdentity,
    DomainProgressBundle,
    EnginePhase,
    EngineProgress,
    EngineRole,
    PrefixCacheReport,
    PromptViewAck,
    PromptViewDescriptor,
    PromptViewIdentity,
    RequestTarget,
    TargetPhase,
    TokenSpan,
    VerificationDiffBundle,
    VerificationDiffPosition,
    VerificationPositionKind,
)
from mm_infer.protocol import SparseDiff
from mm_infer.protocol.phase3 import (
    Phase3MassLedger, Phase3RoleWork, Phase3WorkSnapshot, SparseMainVocabDist,
)


def phase3_ledger_to_wire(ledger: Phase3MassLedger) -> dpb.Phase3MassLedgerWire:
    return dpb.Phase3MassLedgerWire(**ledger.__dict__)


def phase3_ledger_from_wire(ledger: dpb.Phase3MassLedgerWire) -> Phase3MassLedger:
    return Phase3MassLedger(
        remaining=ledger.remaining,
        committed=ledger.committed,
        unknown=ledger.unknown,
        impossible=ledger.impossible,
        ngram=ledger.ngram,
        dropped=ledger.dropped,
        dropped_topk=ledger.dropped_topk,
        dropped_theta=ledger.dropped_theta,
        dropped_numeric=ledger.dropped_numeric,
    )


def phase3_work_to_wire(work: Phase3WorkSnapshot) -> dpb.Phase3WorkSnapshotWire:
    return dpb.Phase3WorkSnapshotWire(
        snapshot_index=work.snapshot_index,
        complete=work.complete,
        base=dpb.Phase3RoleWorkWire(**work.base.as_dict()),
        domain=dpb.Phase3RoleWorkWire(**work.domain.as_dict()),
    )


def phase3_work_from_wire(work: dpb.Phase3WorkSnapshotWire) -> Phase3WorkSnapshot:
    # A present outer message with missing roles cannot be mistaken for measured zeros.
    if not work.HasField("base") or not work.HasField("domain"):
        raise ValueError("work snapshot must contain both roles")
    keys = Phase3RoleWork.__dataclass_fields__
    return Phase3WorkSnapshot(
        snapshot_index=int(work.snapshot_index),
        complete=bool(work.complete),
        base=Phase3RoleWork(**{key: int(getattr(work.base, key)) for key in keys}),
        domain=Phase3RoleWork(**{key: int(getattr(work.domain, key)) for key in keys}),
    )


def phase3_dist_to_wire(dist: SparseMainVocabDist) -> dpb.SparseMainVocabDistWire:
    wire = dpb.SparseMainVocabDistWire(
        token_ids=dist.token_ids,
        domain_logprobs=dist.domain_logprobs,
        base_logprobs=dist.base_logprobs,
        domain_ledger=phase3_ledger_to_wire(dist.domain_ledger),
        base_ledger=phase3_ledger_to_wire(dist.base_ledger),
        forward_count=dist.forward_count,
        round_depth=dist.round_depth,
        reached_max_depth=dist.reached_max_depth,
        committer_seconds=dist.committer_seconds,
        assigner_seconds=dist.assigner_seconds,
        tree_forward_seconds=dist.tree_forward_seconds,
        payload_ready_seconds=dist.payload_ready_seconds,
    )
    if dist.work is not None:
        wire.work.CopyFrom(phase3_work_to_wire(dist.work))
    return wire


def phase3_dist_from_wire(dist: dpb.SparseMainVocabDistWire) -> SparseMainVocabDist:
    return SparseMainVocabDist(
        token_ids=list(dist.token_ids),
        domain_logprobs=list(dist.domain_logprobs),
        base_logprobs=list(dist.base_logprobs),
        domain_ledger=phase3_ledger_from_wire(dist.domain_ledger),
        base_ledger=phase3_ledger_from_wire(dist.base_ledger),
        forward_count=dist.forward_count,
        round_depth=dist.round_depth,
        reached_max_depth=dist.reached_max_depth,
        committer_seconds=dist.committer_seconds,
        assigner_seconds=dist.assigner_seconds,
        tree_forward_seconds=dist.tree_forward_seconds,
        payload_ready_seconds=dist.payload_ready_seconds,
        work=phase3_work_from_wire(dist.work) if dist.HasField("work") else None,
    )


def cache_report_to_wire(report: PrefixCacheReport) -> dpb.PrefixCacheReportWire:
    return dpb.PrefixCacheReportWire(
        protocol_version=report.protocol_version,
        service_id=report.service_id,
        request_id=report.request_id,
        tokenizer_id=report.tokenizer_id,
        prompt_hash=report.prompt_hash,
        prompt_len=report.prompt_len,
        block_size=report.block_size,
        prefix_cache_enabled=report.prefix_cache_enabled,
        num_local_cached_tokens=report.num_local_cached_tokens,
        num_external_cached_tokens=report.num_external_cached_tokens,
        cache_salt=report.cache_salt or "",
    )


def cache_report_from_wire(report: dpb.PrefixCacheReportWire) -> PrefixCacheReport:
    return PrefixCacheReport(
        protocol_version=report.protocol_version,
        service_id=report.service_id,
        request_id=report.request_id,
        tokenizer_id=report.tokenizer_id,
        prompt_hash=report.prompt_hash,
        prompt_len=report.prompt_len,
        block_size=report.block_size,
        prefix_cache_enabled=report.prefix_cache_enabled,
        num_local_cached_tokens=report.num_local_cached_tokens,
        num_external_cached_tokens=report.num_external_cached_tokens,
        cache_salt=report.cache_salt or None,
    )


def prompt_view_descriptor_to_wire(
    descriptor: PromptViewDescriptor,
) -> dpb.PromptViewDescriptorWire:
    return dpb.PromptViewDescriptorWire(
        subquery_id=descriptor.subquery_id,
        revision=descriptor.revision,
        view_id=descriptor.view_id,
        policy_id=descriptor.policy_id,
        policy_version=descriptor.policy_version,
        tokenizer_id=descriptor.tokenizer_id,
        source_prompt_hash=descriptor.source_prompt_hash,
        source_token_count=descriptor.source_token_count,
        domain_prompt_hash=descriptor.domain_prompt_hash,
        domain_token_count=descriptor.domain_token_count,
        domain_context_limit=descriptor.domain_context_limit,
        output_reserve=descriptor.output_reserve,
        safety_margin=descriptor.safety_margin,
        hard_next_token_guard=descriptor.hard_next_token_guard,
        prompt_budget=descriptor.prompt_budget,
        kept_spans=[_span_to_wire(span) for span in descriptor.kept_spans],
        omitted_spans=[_span_to_wire(span) for span in descriptor.omitted_spans],
        canonical_start_index=descriptor.canonical_start_index,
        parent_view_id=descriptor.parent_view_id,
        source_output_token_count=descriptor.source_output_token_count,
        source_output_hash=descriptor.source_output_hash,
        source_kind=descriptor.source_kind,
    )


def prompt_view_descriptor_from_wire(
    descriptor: dpb.PromptViewDescriptorWire,
) -> PromptViewDescriptor:
    return PromptViewDescriptor(
        subquery_id=int(descriptor.subquery_id),
        revision=int(descriptor.revision),
        view_id=descriptor.view_id,
        policy_id=descriptor.policy_id,
        policy_version=descriptor.policy_version,
        tokenizer_id=descriptor.tokenizer_id,
        source_prompt_hash=descriptor.source_prompt_hash,
        source_token_count=descriptor.source_token_count,
        domain_prompt_hash=descriptor.domain_prompt_hash,
        domain_token_count=descriptor.domain_token_count,
        domain_context_limit=descriptor.domain_context_limit,
        output_reserve=descriptor.output_reserve,
        safety_margin=descriptor.safety_margin,
        hard_next_token_guard=descriptor.hard_next_token_guard,
        prompt_budget=descriptor.prompt_budget,
        kept_spans=tuple(_span_from_wire(span) for span in descriptor.kept_spans),
        omitted_spans=tuple(
            _span_from_wire(span) for span in descriptor.omitted_spans
        ),
        canonical_start_index=int(descriptor.canonical_start_index),
        parent_view_id=descriptor.parent_view_id,
        source_output_token_count=int(descriptor.source_output_token_count),
        source_output_hash=descriptor.source_output_hash,
        source_kind=descriptor.source_kind,
    )


def prompt_view_ack_to_wire(ack: PromptViewAck) -> dpb.PromptViewAckWire:
    return dpb.PromptViewAckWire(
        request_id=ack.request_id,
        subquery_id=ack.subquery_id,
        revision=ack.revision,
        view_id=ack.view_id,
        domain_prompt_hash=ack.domain_prompt_hash,
        domain_token_count=ack.domain_token_count,
    )


def prompt_view_ack_from_wire(ack: dpb.PromptViewAckWire) -> PromptViewAck:
    return PromptViewAck(
        request_id=ack.request_id,
        subquery_id=int(ack.subquery_id),
        revision=int(ack.revision),
        view_id=ack.view_id,
        domain_prompt_hash=ack.domain_prompt_hash,
        domain_token_count=ack.domain_token_count,
    )


def canonical_identity_to_wire(
    canonical: CanonicalIdentity,
) -> dpb.CanonicalIdentityWire:
    view = canonical.prompt_view
    return dpb.CanonicalIdentityWire(
        request_id=view.request_id,
        subquery_id=view.subquery_id,
        revision=view.revision,
        view_id=view.view_id,
        canonical_index=canonical.canonical_index,
    )


def canonical_identity_from_wire(
    canonical: dpb.CanonicalIdentityWire,
) -> CanonicalIdentity:
    return CanonicalIdentity(
        prompt_view=PromptViewIdentity(
            request_id=canonical.request_id,
            subquery_id=int(canonical.subquery_id),
            revision=int(canonical.revision),
            view_id=canonical.view_id,
        ),
        canonical_index=int(canonical.canonical_index),
    )


def engine_progress_to_wire(progress: EngineProgress) -> dpb.EngineProgressWire:
    wire = dpb.EngineProgressWire(
        canonical_identity=canonical_identity_to_wire(progress.canonical),
        engine_role=progress.engine_role.value,
        phase=progress.phase.value,
        num_computed_tokens=progress.num_computed_tokens,
        progress_epoch=progress.progress_epoch,
    )
    if progress.cache_observation is not None:
        wire.cache_observation.CopyFrom(
            cache_report_to_wire(progress.cache_observation)
        )
    return wire


def engine_progress_from_wire(progress: dpb.EngineProgressWire) -> EngineProgress:
    return EngineProgress(
        canonical=canonical_identity_from_wire(progress.canonical_identity),
        engine_role=EngineRole(progress.engine_role),
        phase=EnginePhase(progress.phase),
        num_computed_tokens=progress.num_computed_tokens,
        progress_epoch=int(progress.progress_epoch),
        cache_observation=(
            cache_report_from_wire(progress.cache_observation)
            if progress.HasField("cache_observation")
            else None
        ),
    )


def progress_bundle_to_wire(
    bundle: DomainProgressBundle,
) -> dpb.DomainProgressBundleWire:
    wire = dpb.DomainProgressBundleWire(
        canonical_identity=canonical_identity_to_wire(bundle.canonical)
    )
    if bundle.base is not None:
        wire.base.CopyFrom(engine_progress_to_wire(bundle.base))
    if bundle.domain_model is not None:
        wire.domain_model.CopyFrom(engine_progress_to_wire(bundle.domain_model))
    return wire


def progress_bundle_from_wire(
    bundle: dpb.DomainProgressBundleWire,
) -> DomainProgressBundle:
    return DomainProgressBundle(
        canonical=canonical_identity_from_wire(bundle.canonical_identity),
        base=(engine_progress_from_wire(bundle.base) if bundle.HasField("base") else None),
        domain_model=(
            engine_progress_from_wire(bundle.domain_model)
            if bundle.HasField("domain_model")
            else None
        ),
    )


def request_target_to_wire(target: RequestTarget) -> dpb.RequestTargetWire:
    return dpb.RequestTargetWire(
        canonical_identity=canonical_identity_to_wire(target.canonical),
        phase=target.phase.value,
        max_computed_tokens=target.max_computed_tokens,
        target_epoch=target.target_epoch,
        proposal_token_ids=target.proposal_token_ids,
        proposal_hash=target.proposal_hash,
    )


def request_target_from_wire(target: dpb.RequestTargetWire) -> RequestTarget:
    return RequestTarget(
        canonical=canonical_identity_from_wire(target.canonical_identity),
        phase=TargetPhase(target.phase),
        max_computed_tokens=target.max_computed_tokens,
        target_epoch=int(target.target_epoch),
        proposal_token_ids=tuple(int(value) for value in target.proposal_token_ids),
        proposal_hash=target.proposal_hash,
    )


def sparse_diff_to_wire(diff: SparseDiff) -> dpb.SparseDiffWire:
    return dpb.SparseDiffWire(
        mode=diff.mode,
        score_space=diff.score_space,
        token_ids=diff.token_ids,
        deltas=diff.deltas,
        mask_token_count=diff.mask_token_count,
        payload_bytes=diff.payload_bytes,
        candidate_token_count=diff.candidate_token_count,
        filtered_token_count=diff.filtered_token_count,
        special_filtered_count=diff.special_filtered_count,
        control_filtered_count=diff.control_filtered_count,
        base_mass=diff.base_mass,
        domain_mass=diff.domain_mass,
        entropy_base=diff.entropy_base,
        entropy_domain=diff.entropy_domain,
        early_exit_reason=diff.early_exit_reason,
        effective_vocab_size=diff.effective_vocab_size or 0,
    )


def sparse_diff_from_wire(diff: dpb.SparseDiffWire) -> SparseDiff:
    return SparseDiff(
        mode=diff.mode,
        score_space=diff.score_space,
        token_ids=list(diff.token_ids),
        deltas=list(diff.deltas),
        mask_token_count=diff.mask_token_count,
        payload_bytes=diff.payload_bytes,
        candidate_token_count=diff.candidate_token_count,
        filtered_token_count=diff.filtered_token_count,
        special_filtered_count=diff.special_filtered_count,
        control_filtered_count=diff.control_filtered_count,
        base_mass=diff.base_mass,
        domain_mass=diff.domain_mass,
        entropy_base=diff.entropy_base,
        entropy_domain=diff.entropy_domain,
        early_exit_reason=diff.early_exit_reason,
        effective_vocab_size=diff.effective_vocab_size or None,
    )


def verification_bundle_to_wire(
    bundle: VerificationDiffBundle,
) -> dpb.VerificationDiffBundleWire:
    return dpb.VerificationDiffBundleWire(
        canonical_identity=canonical_identity_to_wire(bundle.canonical),
        dispatch_id=bundle.dispatch_id,
        proposal_token_ids=bundle.proposal_token_ids,
        proposal_hash=bundle.proposal_hash,
        positions=[
            dpb.VerificationDiffPositionWire(
                position_index=position.position_index,
                position_kind=position.position_kind.value,
                prefix_hash=position.prefix_hash,
                sparse_diff=sparse_diff_to_wire(position.sparse_diff),
            )
            for position in bundle.positions
        ],
    )


def verification_bundle_from_wire(
    bundle: dpb.VerificationDiffBundleWire,
) -> VerificationDiffBundle:
    return VerificationDiffBundle(
        canonical=canonical_identity_from_wire(bundle.canonical_identity),
        dispatch_id=int(bundle.dispatch_id),
        proposal_token_ids=tuple(int(value) for value in bundle.proposal_token_ids),
        proposal_hash=bundle.proposal_hash,
        positions=tuple(
            VerificationDiffPosition(
                position_index=position.position_index,
                position_kind=VerificationPositionKind(position.position_kind),
                prefix_hash=position.prefix_hash,
                sparse_diff=sparse_diff_from_wire(position.sparse_diff),
            )
            for position in bundle.positions
        ),
    )


def _span_to_wire(span: TokenSpan) -> dpb.TokenSpanWire:
    return dpb.TokenSpanWire(start=span.start, end=span.end)


def _span_from_wire(span: dpb.TokenSpanWire) -> TokenSpan:
    return TokenSpan(start=span.start, end=span.end)
