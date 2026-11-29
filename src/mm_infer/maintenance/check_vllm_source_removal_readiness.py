#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import site
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mm_infer.vllm_bridge.install_contract import (  # noqa: E402
    VllmInstallContractError,
    validate_vllm_install_contract,
)
from mm_infer.maintenance.vllm_patch_manifest import (  # noqa: E402
    validate_patch_manifest,
)


RUNTIME_MANIFEST_PATH = PROJECT_ROOT / "configs" / "locks" / "vllm-runtime.json"
PATCH_MANIFEST_PATH = PROJECT_ROOT / "patches" / "vllm" / "manifest.json"
WHEEL_DIR = PROJECT_ROOT / "artifacts" / "vllm" / "wheel"
SOURCE_TREE = PROJECT_ROOT / "third_party" / "vllm"
RUNTIME_SCAN_ROOTS = (
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "scripts",
    PROJECT_ROOT / "src",
)
ALLOWED_GUARD_REFERENCES = {
    PROJECT_ROOT / "src" / "mm_infer" / "maintenance" / "verify_vllm_install.py",
    PROJECT_ROOT / "src" / "mm_infer" / "maintenance" / "check_vllm_source_removal_readiness.py",
    PROJECT_ROOT / "src" / "mm_infer" / "vllm_bridge" / "install_contract.py",
}
SCANNED_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".json", ".toml"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check whether third_party/vllm can be removed safely"
    )
    parser.add_argument(
        "--require-source-absent",
        action="store_true",
        help="Fail unless third_party/vllm has already been removed.",
    )
    args = parser.parse_args()

    errors: list[str] = []
    result: dict[str, object] = {
        "source_tree": str(SOURCE_TREE),
        "source_tree_present": SOURCE_TREE.exists(),
    }

    try:
        manifest = json.loads(RUNTIME_MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        errors.append(f"cannot read runtime manifest: {exc}")
        manifest = {}

    wheel_info = manifest.get("wheel", {})
    wheel = WHEEL_DIR / str(wheel_info.get("filename", ""))
    result["wheel"] = str(wheel)
    if not wheel.is_file():
        errors.append(f"locked wheel is missing: {wheel}")
    else:
        actual_sha = _sha256_file(wheel)
        result["wheel_sha256"] = actual_sha
        if actual_sha != wheel_info.get("sha256"):
            errors.append(
                f"wheel SHA-256 mismatch: actual={actual_sha} "
                f"expected={wheel_info.get('sha256')}"
            )
        for suffix in (".sha256", ".build-info"):
            sidecar = wheel.with_name(wheel.name + suffix)
            if not sidecar.is_file():
                errors.append(f"wheel sidecar is missing: {sidecar}")

    try:
        report = validate_vllm_install_contract(RUNTIME_MANIFEST_PATH)
        result["installed_version"] = report.version
        result["installed_root"] = str(report.distribution_root)
    except VllmInstallContractError as exc:
        errors.append(str(exc))

    distribution = importlib.metadata.distribution("vllm")
    direct_url_text = distribution.read_text("direct_url.json") or ""
    result["direct_url"] = json.loads(direct_url_text) if direct_url_text else None
    editable_markers = sorted(
        str(path)
        for root in map(Path, site.getsitepackages())
        for pattern in ("__editable__.vllm*.pth", "*vllm*.egg-link")
        for path in root.glob(pattern)
    )
    result["editable_markers"] = editable_markers
    if editable_markers:
        errors.append(f"editable vLLM markers remain: {editable_markers}")
    source_sys_path = [path for path in sys.path if "third_party/vllm" in path]
    result["source_sys_path"] = source_sys_path
    if source_sys_path:
        errors.append(f"sys.path still contains the vLLM source tree: {source_sys_path}")

    binary_root = Path(distribution.locate_file("")).resolve()
    patch_manifest, patch_errors = validate_patch_manifest(
        manifest_path=PATCH_MANIFEST_PATH,
        runtime_lock_path=RUNTIME_MANIFEST_PATH,
        compat_binary_root=binary_root,
    )
    errors.extend(patch_errors)
    result["compatible_binary_root"] = str(binary_root)
    result["compatible_binary_count"] = (
        len(patch_manifest.get("compat_binary_sha256", {}))
        if not patch_errors
        else 0
    )

    runtime_references = _find_runtime_source_references()
    result["runtime_source_references"] = runtime_references
    if runtime_references:
        errors.append(
            "runtime files still reference third_party/vllm: "
            + ", ".join(runtime_references)
        )

    if args.require_source_absent and SOURCE_TREE.exists():
        errors.append(f"source tree is still present: {SOURCE_TREE}")

    result["ok"] = not errors
    result["errors"] = errors
    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if not errors else 1


def _find_runtime_source_references() -> list[str]:
    references: list[str] = []
    for root in RUNTIME_SCAN_ROOTS:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in SCANNED_SUFFIXES:
                continue
            if path in ALLOWED_GUARD_REFERENCES:
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if "third_party/vllm" in content:
                references.append(str(path.relative_to(PROJECT_ROOT)))
    return sorted(references)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
