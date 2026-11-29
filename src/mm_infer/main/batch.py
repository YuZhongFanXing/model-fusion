"""Coordinate terminal commits, SubQuery handoffs and one Domain batch advance."""
from __future__ import annotations


from mm_infer.protocol import (
    AdvanceBatchMessage,
    AdvanceEntryMessage,
    PrefixCacheReport,
    cache_report_to_trace_record,
)


from .session import MainDataPlaneBatchItem, MainDataPlaneStepResult
from .rpc_operation import RpcOperation, run_synchronously


def advance_domain_batch(items: list[MainDataPlaneBatchItem]) -> dict[str, MainDataPlaneStepResult]:
    return run_synchronously(advance_domain_batch_transaction(items))


def advance_domain_batch_transaction(items: list[MainDataPlaneBatchItem]):
    if not items:
        return {}
    first = items[0]
    client = first.session.domain_client
    domain_id = first.session.domain_id
    protocol_version = first.session.protocol_version
    if any(
        item.session.domain_client is not client
        or item.session.domain_id != domain_id
        or item.session.protocol_version != protocol_version
        for item in items
    ):
        raise ValueError("a Domain batch must share one client, domain, and protocol version")

    terminal_by_request = {
        item.request_id: bool(item.finish_reason) for item in items
    }
    rollover_by_request = {
        item.request_id: (
            item.is_generate_step
            and not terminal_by_request[item.request_id]
            and item.session.needs_subquery_rollover(
                previous_event=item.previous_event,
                verification_width=len(item.proposal_token_ids) + 1,
            )
        )
        for item in items
    }
    precommitted_request_ids: set[str] = set()
    failed_results: dict[str, MainDataPlaneStepResult] = {}
    terminal_results: dict[str, MainDataPlaneStepResult] = {}
    if any(rollover_by_request.values()) or any(terminal_by_request.values()):
        precommit_items = [
            item
            for item in items
            if item.previous_event is not None
            or rollover_by_request[item.request_id]
            or terminal_by_request[item.request_id]
        ]
        precommit_entries = [
            item.session.build_commit_entry(
                item.previous_event,
                finished=(
                    rollover_by_request[item.request_id]
                    or terminal_by_request[item.request_id]
                ),
                finish_reason=(
                    "subquery_rollover"
                    if rollover_by_request[item.request_id]
                    else item.finish_reason
                ),
            )
            for item in precommit_items
        ]
        attempts = max(
            (
                item.session.subquery_config.rpc_retry_attempts
                if rollover_by_request[item.request_id]
                else 1
            )
            for item in precommit_items
        )
        precommit_result = None
        last_error: Exception | None = None
        for _attempt in range(attempts):
            try:
                precommit_result = yield RpcOperation(client, "advance_batch",
                    AdvanceBatchMessage(
                        protocol_version=protocol_version,
                        domain_id=domain_id,
                        batch_id=first.step_id,
                        entries=precommit_entries,
                    )
                )
                break
            except (ConnectionError, TimeoutError, OSError) as exc:
                last_error = exc
        if precommit_result is None:
            assert last_error is not None
            return {
                item.request_id: MainDataPlaneStepResult(
                    error_code="DomainUnavailable",
                    error_message=f"domain is unavailable: {last_error}",
                    domain_result=None,
                )
                for item in items
            }
        if precommit_result.error_code:
            return {
                item.request_id: MainDataPlaneStepResult(
                    error_code=precommit_result.error_code,
                    error_message=precommit_result.error_message,
                    domain_result=None,
                )
                for item in items
            }
        for item in precommit_items:
            item.session.accept_commit_success(
                item.previous_event,
                finished=(
                    rollover_by_request[item.request_id]
                    or terminal_by_request[item.request_id]
                ),
                rollover=rollover_by_request[item.request_id],
            )
            precommitted_request_ids.add(item.request_id)
            if terminal_by_request[item.request_id]:
                terminal_results[item.request_id] = MainDataPlaneStepResult(
                    error_code=None,
                    error_message="",
                    domain_result=None,
                )
        for item in precommit_items:
            if not rollover_by_request[item.request_id]:
                continue
            try:
                yield from item.session.open_next_subquery_transaction()
            except (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
                item.session.subquery_state = "client_error"
                yield from item.session.cleanup_failed_rollover_transaction(str(exc))
                failed_results[item.request_id] = MainDataPlaneStepResult(
                    error_code="SubQueryOpenFailed",
                    error_message=str(exc),
                    domain_result=None,
                )

    dispatch_items = [
        item
        for item in items
        if item.request_id not in failed_results
        and not terminal_by_request[item.request_id]
    ]
    if not dispatch_items:
        terminal_results.update(failed_results)
        return terminal_results

    entries: list[AdvanceEntryMessage] = []
    reports: dict[str, PrefixCacheReport] = {}
    for batch_index, item in enumerate(dispatch_items):
        entry, report = item.session.build_advance_entry(
            request_id=item.request_id,
            step_id=item.step_id,
            dispatch_id=item.dispatch_id,
            batch_index=batch_index,
            tokens_to_advance=item.tokens_to_advance,
            is_generate_step=item.is_generate_step,
            previous_event=(
                None
                if item.request_id in precommitted_request_ids
                else item.previous_event
            ),
            proposal_token_ids=item.proposal_token_ids,
        )
        entries.append(entry)
        reports[item.request_id] = report
    try:
        batch_result = yield RpcOperation(client, "advance_batch",
            AdvanceBatchMessage(
                protocol_version=protocol_version,
                domain_id=domain_id,
                batch_id=first.step_id,
                entries=entries,
            )
        )
    except (ConnectionError, TimeoutError, OSError) as exc:
        unavailable_results = {
            item.request_id: MainDataPlaneStepResult(
                error_code="DomainUnavailable",
                error_message=f"domain is unavailable: {exc}",
                domain_result=None,
                main_cache_report=cache_report_to_trace_record(reports[item.request_id]),
            )
            for item in dispatch_items
        }
        unavailable_results.update(failed_results)
        unavailable_results.update(terminal_results)
        return unavailable_results
    if batch_result.error_code:
        error_results = {
            item.request_id: MainDataPlaneStepResult(
                error_code=batch_result.error_code,
                error_message=batch_result.error_message,
                domain_result=None,
                main_cache_report=cache_report_to_trace_record(reports[item.request_id]),
            )
            for item in dispatch_items
        }
        error_results.update(failed_results)
        error_results.update(terminal_results)
        return error_results
    by_request = {result.request_id: result for result in batch_result.step_results}
    expected = {item.request_id for item in dispatch_items}
    if set(by_request) != expected or len(by_request) != len(batch_result.step_results):
        raise RuntimeError(
            "Domain batch result request IDs do not match entries: "
            f"expected={sorted(expected)} received={sorted(by_request)}"
        )
    accepted_results = {
        item.request_id: item.session.accept_advance_result(
            result=by_request[item.request_id],
            main_report=reports[item.request_id],
            tokens_to_advance=item.tokens_to_advance,
            is_generate_step=item.is_generate_step,
            expected_request_id=item.request_id,
            expected_step_id=item.step_id,
            expected_dispatch_id=item.dispatch_id,
        )
        for item in dispatch_items
    }
    for item in dispatch_items:
        result = accepted_results[item.request_id]
        if (
            result.error_code is None
            and item.previous_event is not None
            and item.request_id not in precommitted_request_ids
        ):
            item.session.record_committed_tokens(item.previous_event)
    accepted_results.update(failed_results)
    accepted_results.update(terminal_results)
    return accepted_results
