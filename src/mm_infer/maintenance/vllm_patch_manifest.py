from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATCH_DIR = PROJECT_ROOT / "patches" / "vllm"
DEFAULT_PATCH_MANIFEST = DEFAULT_PATCH_DIR / "manifest.json"
DEFAULT_RUNTIME_LOCK = PROJECT_ROOT / "configs" / "locks" / "vllm-runtime.json"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PATCH_NAME_RE = re.compile(r"^(\d{4})-[a-z0-9][a-z0-9-]*\.patch$")
_PATCH_SUBJECT_RE = re.compile(r"^Subject: \[PATCH (\d+)/(\d+)\] ", re.MULTILINE)
_PATCH_BASE_COMMIT_RE = re.compile(r"^Base-Commit: ([0-9a-f]{40})$", re.MULTILINE)


class VllmPatchManifestError(ValueError):
    pass


def load_patch_manifest(path: str | Path = DEFAULT_PATCH_MANIFEST) -> dict[str, object]:
    resolved = Path(path)
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise VllmPatchManifestError(
            f"cannot read vLLM patch manifest {resolved}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise VllmPatchManifestError("vLLM patch manifest root must be an object")
    return payload


def validate_patch_manifest(
    *,
    manifest_path: str | Path = DEFAULT_PATCH_MANIFEST,
    patch_dir: str | Path = DEFAULT_PATCH_DIR,
    runtime_lock_path: str | Path | None = DEFAULT_RUNTIME_LOCK,
    patched_tree_root: str | Path | None = None,
    compat_binary_root: str | Path | None = None,
) -> tuple[dict[str, object], list[str]]:
    try:
        manifest = load_patch_manifest(manifest_path)
    except VllmPatchManifestError as exc:
        return {}, [str(exc)]

    errors: list[str] = []
    if manifest.get("schema_version") != 1:
        errors.append("vLLM patch manifest schema_version must be 1")

    upstream = manifest.get("upstream")
    if not isinstance(upstream, dict):
        errors.append("vLLM patch manifest upstream must be an object")
        upstream = {}
    commit = upstream.get("commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        errors.append("vLLM patch manifest upstream.commit must be a full Git SHA")
    repository = upstream.get("repository")
    if not isinstance(repository, str) or not repository:
        errors.append("vLLM patch manifest upstream.repository must be a string")

    patch_entries = manifest.get("patches")
    if not isinstance(patch_entries, list) or not patch_entries:
        errors.append("vLLM patch manifest patches must be a non-empty array")
        patch_entries = []

    resolved_patch_dir = Path(patch_dir)
    listed_names: list[str] = []
    total = len(patch_entries)
    for index, entry in enumerate(patch_entries, start=1):
        if not isinstance(entry, dict):
            errors.append(f"patch entry {index} must be an object")
            continue
        name = entry.get("file")
        expected_hash = entry.get("sha256")
        if not isinstance(name, str) or _PATCH_NAME_RE.fullmatch(name) is None:
            errors.append(f"patch entry {index} has an invalid file name: {name!r}")
            continue
        listed_names.append(name)
        prefix = int(_PATCH_NAME_RE.fullmatch(name).group(1))
        if prefix != index:
            errors.append(
                f"patch entry {index} must use the {index:04d} prefix: {name}"
            )
        if not _valid_sha256(expected_hash):
            errors.append(f"patch entry {index} has an invalid sha256: {expected_hash!r}")
            continue
        path = resolved_patch_dir / name
        errors.extend(_verify_file(path, str(expected_hash), label="patch"))
        try:
            source = path.read_text(encoding="utf-8")
        except OSError:
            continue
        subject = _PATCH_SUBJECT_RE.search(source)
        if subject is None:
            errors.append(f"patch subject is missing sequence metadata: {name}")
        elif (int(subject.group(1)), int(subject.group(2))) != (index, total):
            errors.append(
                f"patch subject sequence mismatch for {name}: "
                f"actual={subject.group(1)}/{subject.group(2)} expected={index}/{total}"
            )
        base_commit = _PATCH_BASE_COMMIT_RE.search(source)
        if base_commit is None:
            errors.append(f"patch Base-Commit is missing or invalid: {name}")
        elif base_commit.group(1) != commit:
            errors.append(
                f"patch Base-Commit mismatch for {name}: "
                f"actual={base_commit.group(1)} expected={commit}"
            )

    if len(listed_names) != len(set(listed_names)):
        errors.append("vLLM patch manifest contains duplicate patch files")
    actual_names = sorted(path.name for path in resolved_patch_dir.glob("*.patch"))
    if actual_names != sorted(listed_names):
        errors.append(
            "patch directory and manifest differ: "
            f"listed={sorted(listed_names)} actual={actual_names}"
        )

    patched_hashes = _hash_mapping(
        manifest.get("patched_tree_sha256"),
        name="patched_tree_sha256",
        errors=errors,
    )
    compat_hashes = _hash_mapping(
        manifest.get("compat_binary_sha256"),
        name="compat_binary_sha256",
        errors=errors,
    )
    if patched_tree_root is not None:
        errors.extend(
            verify_hash_mapping(
                Path(patched_tree_root),
                patched_hashes,
                label="patched tree",
            )
        )
    if compat_binary_root is not None:
        errors.extend(
            verify_hash_mapping(
                Path(compat_binary_root),
                compat_hashes,
                label="compatible binary",
            )
        )
    if runtime_lock_path is not None:
        errors.extend(
            _validate_runtime_lock(
                Path(runtime_lock_path),
                patched_hashes=patched_hashes,
            )
        )
    return manifest, errors


def verify_hash_mapping(
    root: Path,
    hashes: Mapping[str, str],
    *,
    label: str,
) -> list[str]:
    errors: list[str] = []
    for relative_path, expected_hash in hashes.items():
        errors.extend(_verify_file(root / relative_path, expected_hash, label=label))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate the ordered vLLM patch and source/binary hash manifest"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_PATCH_MANIFEST)
    parser.add_argument("--patch-dir", type=Path, default=DEFAULT_PATCH_DIR)
    runtime_lock = parser.add_mutually_exclusive_group()
    runtime_lock.add_argument(
        "--runtime-lock",
        type=Path,
        default=DEFAULT_RUNTIME_LOCK,
    )
    runtime_lock.add_argument(
        "--skip-runtime-lock",
        action="store_true",
        help="Skip the runtime-lock cross-check while staging a replacement wheel.",
    )
    parser.add_argument("--patched-tree-root", type=Path)
    parser.add_argument("--compat-binary-root", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--print-series", action="store_true")
    output.add_argument("--print-upstream-commit", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    manifest, errors = validate_patch_manifest(
        manifest_path=args.manifest,
        patch_dir=args.patch_dir,
        runtime_lock_path=None if args.skip_runtime_lock else args.runtime_lock,
        patched_tree_root=args.patched_tree_root,
        compat_binary_root=args.compat_binary_root,
    )
    if errors:
        if not args.quiet:
            print(json.dumps({"ok": False, "errors": errors}, indent=2), file=sys.stderr)
        return 1
    if args.print_series:
        for entry in manifest["patches"]:
            print(entry["file"])
    elif args.print_upstream_commit:
        print(manifest["upstream"]["commit"])
    elif not args.quiet:
        print(
            json.dumps(
                {
                    "ok": True,
                    "manifest": str(args.manifest),
                    "upstream_commit": manifest["upstream"]["commit"],
                    "patch_count": len(manifest["patches"]),
                    "patched_tree_file_count": len(manifest["patched_tree_sha256"]),
                    "compat_binary_count": len(manifest["compat_binary_sha256"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
    return 0


def _hash_mapping(
    value: object,
    *,
    name: str,
    errors: list[str],
) -> dict[str, str]:
    if not isinstance(value, dict) or not value:
        errors.append(f"vLLM patch manifest {name} must be a non-empty object")
        return {}
    result: dict[str, str] = {}
    for relative_path, expected_hash in value.items():
        path = Path(str(relative_path))
        if (
            not isinstance(relative_path, str)
            or path.is_absolute()
            or ".." in path.parts
            or not relative_path
        ):
            errors.append(f"{name} has an invalid relative path: {relative_path!r}")
            continue
        if not _valid_sha256(expected_hash):
            errors.append(f"{name} has an invalid sha256 for {relative_path}")
            continue
        result[relative_path] = str(expected_hash)
    return result


def _validate_runtime_lock(
    path: Path,
    *,
    patched_hashes: Mapping[str, str],
) -> list[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        installed_hashes = payload["installed_file_sha256"]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return [f"cannot read vLLM runtime lock {path}: {exc}"]
    if not isinstance(installed_hashes, dict):
        return ["vLLM runtime lock installed_file_sha256 must be an object"]
    return [
        f"patched tree hash disagrees with runtime lock for {relative_path}: "
        f"patch_manifest={expected_hash} runtime_lock={installed_hashes.get(relative_path)}"
        for relative_path, expected_hash in patched_hashes.items()
        if installed_hashes.get(relative_path) != expected_hash
    ]


def _verify_file(path: Path, expected_hash: str, *, label: str) -> list[str]:
    if not path.is_file():
        return [f"{label} file is missing: {path}"]
    actual_hash = _sha256_file(path)
    if actual_hash != expected_hash:
        return [
            f"{label} hash mismatch: {path} "
            f"actual={actual_hash} expected={expected_hash}"
        ]
    return []


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
