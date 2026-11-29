from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = PROJECT_ROOT / "configs" / "locks" / "vllm-runtime.json"

ENGINE_CORE_PATH = "vllm/v1/engine/core.py"
GPU_MODEL_RUNNER_PATH = "vllm/v1/worker/gpu_model_runner.py"
SCHEDULER_OUTPUT_PATH = "vllm/v1/core/sched/output.py"
SCHEDULER_PATH = "vllm/v1/core/sched/scheduler.py"
ENGINE_HOOK_PATH = "vllm/v1/engine/mm_infer_phase1_hook.py"
WORKER_HOOK_PATH = "vllm/v1/worker/mm_infer_phase1_hook.py"
SAMPLER_PATH = "vllm/v1/sample/sampler.py"
SAMPLER_HOOK_PATH = "vllm/v1/sample/mm_infer_phase1_hook.py"

REQUIRED_SOURCE_PATHS = (
    ENGINE_CORE_PATH,
    GPU_MODEL_RUNNER_PATH,
    SCHEDULER_OUTPUT_PATH,
    ENGINE_HOOK_PATH,
    WORKER_HOOK_PATH,
)
RESIDENT_SOURCE_PATHS = (SAMPLER_PATH, SAMPLER_HOOK_PATH, SCHEDULER_PATH)

ENGINE_CORE_CALLS = {
    "maybe_abort_phase1_request_sessions",
    "maybe_fail_phase1_requests",
    "maybe_finish_phase1_request_sessions",
    "maybe_open_phase1_request_session",
    "maybe_publish_phase1_canonical_commits",
    "maybe_require_phase1_batch_queue_drain",
    "maybe_register_phase1_step_dispatch",
}
GPU_MODEL_RUNNER_CALLS = {
    "maybe_apply_phase1_pre_sampling_fusion",
    "maybe_capture_phase1_raw_logits",
    "maybe_capture_phase1_verification_logits",
    "maybe_override_phase1_sampled_tokens",
}
ENGINE_HOOK_FUNCTIONS = ENGINE_CORE_CALLS | {
    "maybe_start_phase1_enginecore_debugpy",
}
WORKER_HOOK_FUNCTIONS = GPU_MODEL_RUNNER_CALLS
RESIDENT_SAMPLER_CALLS = {"maybe_capture_phase1_processed_logits"}
CACHE_FIELDS = {
    "num_local_cached_tokens",
    "num_external_cached_tokens",
}
SCHEDULER_DISPATCH_FIELDS = {
    "mm_infer_dispatch_id",
    "mm_infer_step_id",
    "mm_infer_external_draft_request_ids",
}


class VllmInstallContractError(RuntimeError):
    """Raised before startup when the installed vLLM contract is incompatible."""


@dataclass(frozen=True)
class VllmInstallContractReport:
    version: str
    distribution_root: Path
    manifest_path: Path
    checked_files: tuple[str, ...]


def validate_vllm_install_contract(
    manifest_path: str | Path | None = None,
    *,
    require_resident_logits_hook: bool = False,
) -> VllmInstallContractReport:
    resolved_manifest = Path(
        manifest_path
        or os.getenv("MM_INFER_VLLM_RUNTIME_LOCK", "")
        or DEFAULT_MANIFEST
    ).resolve()
    try:
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise VllmInstallContractError(
            f"cannot read vLLM runtime manifest {resolved_manifest}: {exc}"
        ) from exc

    errors: list[str] = []
    try:
        distribution = importlib.metadata.distribution("vllm")
    except importlib.metadata.PackageNotFoundError as exc:
        raise VllmInstallContractError("vLLM distribution is not installed") from exc

    actual_version = distribution.version
    expected_version = str(manifest.get("packages", {}).get("vllm", ""))
    if actual_version != expected_version:
        errors.append(
            f"vLLM version mismatch: actual={actual_version!r} "
            f"expected={expected_version!r}"
        )

    distribution_root = Path(distribution.locate_file("")).resolve()
    module_path = Path(distribution.locate_file("vllm/__init__.py")).resolve()
    if "third_party/vllm" in module_path.as_posix():
        errors.append(f"vLLM resolves to the source tree: {module_path}")

    direct_url_text = distribution.read_text("direct_url.json")
    if direct_url_text:
        try:
            direct_url = json.loads(direct_url_text)
            if direct_url.get("dir_info", {}).get("editable") is True:
                errors.append("vLLM is installed in editable mode")
        except (TypeError, ValueError) as exc:
            errors.append(f"invalid vLLM direct_url.json: {exc}")

    sources: dict[str, str] = {}
    installed_hashes = manifest.get("installed_file_sha256", {})
    required_source_paths = REQUIRED_SOURCE_PATHS + (
        RESIDENT_SOURCE_PATHS if require_resident_logits_hook else ()
    )
    for relative_path in required_source_paths:
        installed_path = Path(distribution.locate_file(relative_path)).resolve()
        try:
            content = installed_path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"required vLLM file is unavailable: {relative_path}: {exc}")
            continue
        sources[relative_path] = content
        expected_hash = installed_hashes.get(relative_path)
        if not expected_hash:
            errors.append(f"manifest does not lock required vLLM file: {relative_path}")
        else:
            actual_hash = _sha256_file(installed_path)
            if actual_hash != expected_hash:
                errors.append(
                    f"vLLM file hash mismatch: {relative_path} "
                    f"actual={actual_hash} expected={expected_hash}"
                )

    for relative_path, expected_hash in installed_hashes.items():
        if relative_path in REQUIRED_SOURCE_PATHS:
            continue
        installed_path = Path(distribution.locate_file(relative_path)).resolve()
        try:
            actual_hash = _sha256_file(installed_path)
        except OSError as exc:
            errors.append(f"locked vLLM file is unavailable: {relative_path}: {exc}")
            continue
        if actual_hash != expected_hash:
            errors.append(
                f"vLLM file hash mismatch: {relative_path} "
                f"actual={actual_hash} expected={expected_hash}"
            )

    errors.extend(
        validate_vllm_source_contracts(
            sources,
            require_resident_logits_hook=require_resident_logits_hook,
        )
    )
    if errors:
        raise VllmInstallContractError(
            "incompatible vLLM installation:\n- " + "\n- ".join(errors)
        )

    return VllmInstallContractReport(
        version=actual_version,
        distribution_root=distribution_root,
        manifest_path=resolved_manifest,
        checked_files=tuple(installed_hashes),
    )


def validate_vllm_source_contracts(
    sources: Mapping[str, str],
    *,
    require_resident_logits_hook: bool = False,
) -> list[str]:
    errors: list[str] = []
    trees: dict[str, ast.Module] = {}
    required_source_paths = REQUIRED_SOURCE_PATHS + (
        RESIDENT_SOURCE_PATHS if require_resident_logits_hook else ()
    )
    for relative_path in required_source_paths:
        source = sources.get(relative_path)
        if source is None:
            errors.append(f"source contract file is missing: {relative_path}")
            continue
        try:
            trees[relative_path] = ast.parse(source, filename=relative_path)
        except SyntaxError as exc:
            errors.append(f"cannot parse {relative_path}: {exc.msg}")

    engine_tree = trees.get(ENGINE_CORE_PATH)
    if engine_tree is not None:
        _require_class_calls(
            errors,
            engine_tree,
            class_name="EngineCore",
            required_calls=ENGINE_CORE_CALLS,
            label="EngineCore Phase 1 injection points",
        )
        _require_ordered_method_calls(
            errors,
            engine_tree,
            class_name="EngineCore",
            method_name="step",
            ordered_calls=(
                "maybe_register_phase1_step_dispatch",
                "execute_model",
                "update_from_output",
                "maybe_publish_phase1_canonical_commits",
                "maybe_finish_phase1_request_sessions",
            ),
            label="EngineCore.step Phase 1 order",
        )
        _require_ordered_method_calls(
            errors,
            engine_tree,
            class_name="EngineCore",
            method_name="step_with_batch_queue",
            ordered_calls=(
                "maybe_require_phase1_batch_queue_drain",
                "maybe_register_phase1_step_dispatch",
                "execute_model",
                "update_from_output",
                "maybe_publish_phase1_canonical_commits",
                "maybe_finish_phase1_request_sessions",
            ),
            label="EngineCore.step_with_batch_queue Phase 1 order",
        )
        _require_class_calls(
            errors,
            engine_tree,
            class_name="EngineCoreProc",
            required_calls={"maybe_start_phase1_enginecore_debugpy"},
            label="EngineCoreProc debug injection point",
        )

    worker_tree = trees.get(GPU_MODEL_RUNNER_PATH)
    if worker_tree is not None:
        _require_class_calls(
            errors,
            worker_tree,
            class_name="GPUModelRunner",
            required_calls=GPU_MODEL_RUNNER_CALLS,
            label="GPUModelRunner Phase 1 injection points",
        )
        _require_ordered_method_calls(
            errors,
            worker_tree,
            class_name="GPUModelRunner",
            method_name="sample_tokens",
            ordered_calls=(
                "maybe_capture_phase1_raw_logits",
                "maybe_apply_phase1_pre_sampling_fusion",
                "maybe_capture_phase1_verification_logits",
                "apply_grammar_bitmask",
                "_sample",
                "maybe_override_phase1_sampled_tokens",
                "_update_states_after_model_execute",
            ),
            label="GPUModelRunner.sample_tokens Phase 1 order",
        )

    scheduler_tree = trees.get(SCHEDULER_OUTPUT_PATH)
    if scheduler_tree is not None:
        scheduler_output_class = _find_class(scheduler_tree, "SchedulerOutput")
        if scheduler_output_class is None:
            errors.append("scheduler contract class is missing: SchedulerOutput")
        else:
            scheduler_output_fields = {
                node.target.id
                for node in scheduler_output_class.body
                if isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
            }
            missing_dispatch_fields = sorted(
                SCHEDULER_DISPATCH_FIELDS - scheduler_output_fields
            )
            if missing_dispatch_fields:
                errors.append(
                    "SchedulerOutput dispatch fields are missing: "
                    f"{missing_dispatch_fields}"
                )
        if "mm_infer_external_draft_request_ids" not in sources.get(
            GPU_MODEL_RUNNER_PATH, ""
        ):
            errors.append(
                "GPUModelRunner external draft ngram trim protection is missing"
            )
        request_class = _find_class(scheduler_tree, "NewRequestData")
        if request_class is None:
            errors.append("scheduler contract class is missing: NewRequestData")
        else:
            fields = {
                node.target.id
                for node in request_class.body
                if isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
            }
            missing_fields = sorted(CACHE_FIELDS - fields)
            if missing_fields:
                errors.append(
                    f"NewRequestData cache fields are missing: {missing_fields}"
                )
            from_request = _find_function(request_class, "from_request")
            keyword_names = set()
            if from_request is not None:
                keyword_names = {
                    keyword.arg
                    for node in ast.walk(from_request)
                    for keyword in (
                        node.keywords if isinstance(node, ast.Call) else []
                    )
                    if keyword.arg is not None
                }
            missing_assignments = sorted(CACHE_FIELDS - keyword_names)
            if missing_assignments:
                errors.append(
                    "NewRequestData.from_request cache assignments are missing: "
                    f"{missing_assignments}"
                )

    _require_module_functions(
        errors,
        trees.get(ENGINE_HOOK_PATH),
        ENGINE_HOOK_FUNCTIONS,
        "Engine Phase 1 Hook",
    )
    _require_module_functions(
        errors,
        trees.get(WORKER_HOOK_PATH),
        WORKER_HOOK_FUNCTIONS,
        "Worker Phase 1 Hook",
    )
    if require_resident_logits_hook:
        scheduler_target_tree = trees.get(SCHEDULER_PATH)
        if scheduler_target_tree is not None:
            scheduler_class = _find_class(scheduler_target_tree, "Scheduler")
            if scheduler_class is None:
                errors.append("scheduler target contract class is missing: Scheduler")
            else:
                required_methods = {
                    "set_request_target",
                    "clear_request_target",
                    "get_request_target_progress",
                }
                methods = {
                    node.name
                    for node in scheduler_class.body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                missing_methods = sorted(required_methods - methods)
                if missing_methods:
                    errors.append(
                        "Scheduler target fence methods are missing: "
                        f"{missing_methods}"
                    )
                set_target = _find_function(scheduler_class, "set_request_target")
                target_args = (
                    {argument.arg for argument in set_target.args.args}
                    if set_target is not None
                    else set()
                )
                if "external_draft_token_ids" not in target_args:
                    errors.append(
                        "Scheduler target fence external draft argument is missing"
                    )
            target_names = {
                node.id
                for node in ast.walk(scheduler_target_tree)
                if isinstance(node, ast.Name)
            }
            if "_mm_infer_target_token_budget" not in target_names:
                errors.append("Scheduler target token budget fence is missing")
            source = sources.get(SCHEDULER_PATH, "")
            if "MM_INFER_PHASE2_SCHEDULER_TARGET_FENCE" not in source:
                errors.append("Scheduler target fence default-off switch is missing")
        sampler_tree = trees.get(SAMPLER_PATH)
        if sampler_tree is not None:
            _require_class_calls(
                errors,
                sampler_tree,
                class_name="Sampler",
                required_calls=RESIDENT_SAMPLER_CALLS,
                label="Sampler resident logits injection point",
            )
            _require_ordered_method_calls(
                errors,
                sampler_tree,
                class_name="Sampler",
                method_name="forward",
                ordered_calls=(
                    "apply_logits_processors",
                    "maybe_capture_phase1_processed_logits",
                    "sample",
                ),
                label="Sampler.forward resident hook order",
            )
        _require_module_functions(
            errors,
            trees.get(SAMPLER_HOOK_PATH),
            RESIDENT_SAMPLER_CALLS,
            "Sampler Phase 1 Hook",
        )
    return errors


def _require_class_calls(
    errors: list[str],
    tree: ast.Module,
    *,
    class_name: str,
    required_calls: set[str],
    label: str,
) -> None:
    class_node = _find_class(tree, class_name)
    if class_node is None:
        errors.append(f"required vLLM class is missing: {class_name}")
        return
    calls = {
        node.func.id
        for node in ast.walk(class_node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    missing = sorted(required_calls - calls)
    if missing:
        errors.append(f"{label} are missing: {missing}")


def _require_module_functions(
    errors: list[str],
    tree: ast.Module | None,
    required_functions: set[str],
    label: str,
) -> None:
    if tree is None:
        return
    functions = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    missing = sorted(required_functions - functions)
    if missing:
        errors.append(f"{label} functions are missing: {missing}")


def _require_ordered_method_calls(
    errors: list[str],
    tree: ast.Module,
    *,
    class_name: str,
    method_name: str,
    ordered_calls: tuple[str, ...],
    label: str,
) -> None:
    class_node = _find_class(tree, class_name)
    if class_node is None:
        return
    method = _find_function(class_node, method_name)
    if method is None:
        errors.append(f"required vLLM method is missing: {class_name}.{method_name}")
        return
    positions: dict[str, int] = {}
    for node in ast.walk(method):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name in ordered_calls:
            positions.setdefault(name, node.lineno)
    missing = [name for name in ordered_calls if name not in positions]
    if missing:
        errors.append(f"{label} calls are missing: {missing}")
        return
    actual_positions = [positions[name] for name in ordered_calls]
    if actual_positions != sorted(actual_positions):
        actual_order = [
            name for name, _line in sorted(positions.items(), key=lambda item: item[1])
        ]
        errors.append(
            f"{label} is invalid: expected={list(ordered_calls)} "
            f"actual={actual_order}"
        )


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef | None:
    return next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == name
        ),
        None,
    )


def _find_function(
    class_node: ast.ClassDef, name: str
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    return next(
        (
            node
            for node in class_node.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ),
        None,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
