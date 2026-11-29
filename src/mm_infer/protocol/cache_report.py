from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from mm_infer.errors.codes import CacheGuardrailErrorCode


@dataclass(frozen=True)
class PrefixCacheReport:
    protocol_version: int
    service_id: str
    request_id: str
    tokenizer_id: str
    prompt_hash: str
    prompt_len: int
    block_size: int
    prefix_cache_enabled: bool
    num_local_cached_tokens: int
    num_external_cached_tokens: int = 0
    cache_salt: str | None = None

    @property
    def num_cached_tokens(self) -> int:
        return self.num_local_cached_tokens + self.num_external_cached_tokens


@dataclass(frozen=True)
class CacheGuardrailResult:
    ok: bool
    error_code: CacheGuardrailErrorCode | None = None
    error_message: str = ""


def stable_prompt_hash(
    prompt_token_ids: list[int],
    *,
    tokenizer_id: str,
    cache_salt: str | None = None,
) -> str:
    payload = {
        "cache_salt": cache_salt or "",
        "prompt_token_ids": prompt_token_ids,
        "tokenizer_id": tokenizer_id,
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def make_prefix_cache_report(
    *,
    service_id: str,
    request_id: str,
    prompt_token_ids: list[int],
    tokenizer_id: str,
    block_size: int,
    prefix_cache_enabled: bool,
    num_local_cached_tokens: int,
    num_external_cached_tokens: int = 0,
    cache_salt: str | None = None,
    protocol_version: int = 3,
) -> PrefixCacheReport:
    return PrefixCacheReport(
        protocol_version=protocol_version,
        service_id=service_id,
        request_id=request_id,
        tokenizer_id=tokenizer_id,
        prompt_hash=stable_prompt_hash(
            prompt_token_ids,
            tokenizer_id=tokenizer_id,
            cache_salt=cache_salt,
        ),
        prompt_len=len(prompt_token_ids),
        block_size=block_size,
        prefix_cache_enabled=prefix_cache_enabled,
        num_local_cached_tokens=num_local_cached_tokens,
        num_external_cached_tokens=num_external_cached_tokens,
        cache_salt=cache_salt,
    )


def validate_prefix_cache_report(
    report: PrefixCacheReport,
    *,
    expected_protocol_version: int,
) -> CacheGuardrailResult:
    """Validate one engine report without comparing it to another engine."""
    invalid = _validate_single_report(report, expected_protocol_version)
    if invalid is None:
        return CacheGuardrailResult(ok=True)
    return CacheGuardrailResult(
        ok=False,
        error_code=invalid,
        error_message=f"cache report failed validation: {invalid}",
    )


def cache_report_to_trace_record(report: PrefixCacheReport) -> dict[str, object]:
    return {
        "protocol_version": report.protocol_version,
        "service_id": report.service_id,
        "request_id": report.request_id,
        "tokenizer_id": report.tokenizer_id,
        "prompt_hash": report.prompt_hash,
        "prompt_len": report.prompt_len,
        "block_size": report.block_size,
        "prefix_cache_enabled": report.prefix_cache_enabled,
        "num_local_cached_tokens": report.num_local_cached_tokens,
        "num_external_cached_tokens": report.num_external_cached_tokens,
        "num_cached_tokens": report.num_cached_tokens,
        "cache_salt": report.cache_salt or "",
    }


def _validate_single_report(
    report: PrefixCacheReport,
    expected_protocol_version: int,
) -> CacheGuardrailErrorCode | None:
    if report.protocol_version != expected_protocol_version:
        return "ProtocolVersionMismatch"
    if report.prompt_len <= 0:
        return "InvalidCacheReport"
    if report.block_size <= 0:
        return "InvalidCacheReport"
    if report.num_local_cached_tokens < 0 or report.num_external_cached_tokens < 0:
        return "InvalidCacheReport"
    if report.num_cached_tokens > report.prompt_len - 1:
        return "InvalidCacheReport"
    if report.prefix_cache_enabled and report.num_cached_tokens % report.block_size != 0:
        return "InvalidCacheReport"
    if not report.prefix_cache_enabled and report.num_cached_tokens != 0:
        return "InvalidCacheReport"
    return None
