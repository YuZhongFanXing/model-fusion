from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from mm_infer.vllm_bridge.install_contract import VllmInstallContractReport


MAIN_HOOKS = {
    "MM_INFER_PHASE1_COMMIT_HOOK",
    "MM_INFER_PHASE1_DISPATCH_HOOK",
    "MM_INFER_PHASE1_LIFECYCLE_HOOK",
    "MM_INFER_PHASE1_MAIN_HOOK",
}
DOMAIN_HOOKS = {
    "MM_INFER_PHASE1_EXTERNAL_TOKEN_GATE",
    "MM_INFER_PHASE1_RESIDENT_LOGITS_HOOK",
}


@dataclass(frozen=True)
class RuntimeIdentity:
    role: str
    acceleration_mode: str
    async_scheduling: bool
    vllm_version: str
    patch_identity: str
    enabled_hooks: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def build_runtime_identity(
    *,
    report: VllmInstallContractReport,
    role: str,
    acceleration_mode: str,
    async_scheduling: bool,
    enabled_hooks: Iterable[str],
    speculative_enabled: bool = False,
) -> RuntimeIdentity:
    hooks = tuple(sorted(set(enabled_hooks)))
    validate_runtime_role(
        role=role,
        acceleration_mode=acceleration_mode,
        async_scheduling=async_scheduling,
        enabled_hooks=hooks,
        speculative_enabled=speculative_enabled,
    )
    return RuntimeIdentity(
        role=role,
        acceleration_mode=acceleration_mode,
        async_scheduling=async_scheduling,
        vllm_version=report.version,
        patch_identity=_sha256(report.manifest_path),
        enabled_hooks=hooks,
    )


def validate_runtime_role(
    *,
    role: str,
    acceleration_mode: str,
    async_scheduling: bool,
    enabled_hooks: Iterable[str],
    speculative_enabled: bool = False,
) -> None:
    if role not in {"main", "domain"}:
        raise ValueError(f"unsupported runtime role: {role!r}")
    if acceleration_mode not in {"baseline", "optimized"}:
        raise ValueError(f"unsupported acceleration mode: {acceleration_mode!r}")
    hooks = set(enabled_hooks)
    if role == "main" and hooks & DOMAIN_HOOKS:
        raise ValueError("Main runtime must not enable Domain resident hooks")
    if role == "domain" and hooks & MAIN_HOOKS:
        raise ValueError("Domain runtime must not enable Main fusion/lifecycle hooks")
    if acceleration_mode != "optimized":
        return
    if role == "main":
        if speculative_enabled and async_scheduling:
            raise ValueError("speculative Main runtime requires synchronous scheduling")
        if not async_scheduling and not speculative_enabled:
            raise ValueError("optimized Main runtime requires async scheduling")
        missing = sorted(MAIN_HOOKS - hooks)
        if missing:
            raise ValueError(f"optimized Main runtime is missing hooks: {missing}")
    else:
        if async_scheduling:
            raise ValueError(
                "optimized Domain runtime requires synchronous vLLM scheduling"
            )
        missing = sorted(DOMAIN_HOOKS - hooks)
        if missing:
            raise ValueError(f"optimized Domain runtime is missing hooks: {missing}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
