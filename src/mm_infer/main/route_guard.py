from __future__ import annotations

import os


def should_route_to_domain(
    *,
    request_id: str,
    prompt_token_ids: list[int] | None,
    request_ids: list[str] | None = None,
    prompt_prefix_token_ids: list[int] | None = None,
) -> bool:
    normalized_request_id = str(request_id)
    native_route_all = os.getenv("MM_INFER_PHASE1_NATIVE_ROUTE_ALL") == "1"
    if (normalized_request_id.startswith(("chatcmpl-mm-main-", "cmpl-mm-main-"))
            and not native_route_all):
        return False
    if normalized_request_id.startswith(("chatcmpl-mm-domain-", "cmpl-mm-domain-")):
        return True
    # Check if prefix check is disabled (e.g., when requests come from Gateway)
    if os.getenv("MM_INFER_PHASE1_DOMAIN_ROUTE_SKIP_PREFIX_CHECK") == "1":
        return True

    if request_ids:
        return request_id in set(request_ids)
    if prompt_prefix_token_ids:
        if prompt_token_ids is None:
            return False
        return list(prompt_token_ids[: len(prompt_prefix_token_ids)]) == list(
            prompt_prefix_token_ids
        )
    return True
