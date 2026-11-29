#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import site
import sys
import sysconfig
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = PROJECT_ROOT / "configs" / "locks" / "vllm-runtime.json"
DEFAULT_WHEEL_DIR = PROJECT_ROOT / "artifacts" / "vllm" / "wheel"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the pinned vLLM runtime")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    wheel = args.wheel or DEFAULT_WHEEL_DIR / manifest["wheel"]["filename"]
    errors: list[str] = []
    result: dict[str, Any] = {
        "manifest": str(args.manifest.resolve()),
        "wheel": str(wheel.resolve()),
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
    }

    _check_equal(errors, "manifest schema", manifest.get("schema_version"), 1)
    _check_equal(
        errors, "Python implementation", sys.implementation.name, manifest["python"]["implementation"]
    )
    _check_equal(errors, "Python version", platform.python_version(), manifest["python"]["version"])
    _check_equal(errors, "Python SOABI", sysconfig.get_config_var("SOABI"), manifest["python"]["soabi"])
    _check_glibc(errors, manifest["python"]["minimum_glibc"])

    for package_name, expected_version in manifest["packages"].items():
        try:
            actual_version = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"{package_name} is not installed")
            continue
        result[f"{package_name}_version"] = actual_version
        _check_equal(errors, f"{package_name} version", actual_version, expected_version)

    try:
        import torch

        result["torch_cuda_runtime"] = torch.version.cuda
        result["torch_cuda_available"] = torch.cuda.is_available()
        _check_equal(
            errors,
            "Torch CUDA runtime",
            torch.version.cuda,
            manifest["cuda"]["torch_runtime"],
        )
        if args.require_gpu and not torch.cuda.is_available():
            errors.append("Torch cannot access a CUDA device")
    except Exception as exc:
        errors.append(f"failed to import torch: {type(exc).__name__}: {exc}")

    _check_wheel(errors, result, wheel, manifest)
    _check_vllm_install(errors, result, manifest)

    result["ok"] = not errors
    result["errors"] = errors
    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if not errors else 1


def _check_wheel(
    errors: list[str], result: dict[str, Any], wheel: Path, manifest: dict[str, Any]
) -> None:
    expected = manifest["wheel"]
    if wheel.name != expected["filename"]:
        errors.append(f"wheel filename mismatch: actual={wheel.name!r} expected={expected['filename']!r}")
    if not wheel.is_file():
        errors.append(f"wheel is missing: {wheel}")
        return
    digest = _sha256_file(wheel)
    result["wheel_sha256"] = digest
    _check_equal(errors, "wheel SHA-256", digest, expected["sha256"])

    try:
        from packaging.tags import sys_tags
        from packaging.utils import parse_wheel_filename

        _, wheel_version, _, tags = parse_wheel_filename(wheel.name)
        result["wheel_parsed_version"] = str(wheel_version)
        result["wheel_tags"] = sorted(str(tag) for tag in tags)
        _check_equal(errors, "wheel parsed version", str(wheel_version), manifest["packages"]["vllm"])
        if not tags.intersection(sys_tags()):
            errors.append(f"wheel tags are incompatible with this interpreter: {sorted(map(str, tags))}")
        if expected["tag"] not in {str(tag) for tag in tags}:
            errors.append(f"wheel does not contain locked tag {expected['tag']!r}")
    except Exception as exc:
        errors.append(f"failed to inspect wheel compatibility: {type(exc).__name__}: {exc}")


def _check_vllm_install(
    errors: list[str], result: dict[str, Any], manifest: dict[str, Any]
) -> None:
    try:
        distribution = importlib.metadata.distribution("vllm")
    except importlib.metadata.PackageNotFoundError:
        errors.append("vllm distribution is not installed")
        return

    try:
        import vllm

        module_path = Path(vllm.__file__).resolve()
        result["vllm_module"] = str(module_path)
    except Exception as exc:
        errors.append(f"failed to import vllm: {type(exc).__name__}: {exc}")
        return

    site_roots = [Path(path).resolve() for path in site.getsitepackages()]
    if not any(module_path.is_relative_to(root) for root in site_roots):
        errors.append(f"vllm is not imported from this environment's site-packages: {module_path}")
    if "third_party/vllm" in module_path.as_posix():
        errors.append(f"vllm still resolves to the source tree: {module_path}")

    editable_pth = [
        str(path)
        for root in site_roots
        for path in root.glob("__editable__.vllm*.pth")
    ]
    result["editable_pth"] = editable_pth
    if editable_pth:
        errors.append(f"editable vllm .pth files remain installed: {editable_pth}")

    direct_url_text = distribution.read_text("direct_url.json")
    result["direct_url"] = None
    if direct_url_text:
        try:
            direct_url = json.loads(direct_url_text)
            result["direct_url"] = direct_url
            if direct_url.get("dir_info", {}).get("editable") is True:
                errors.append(f"vllm direct_url is editable: {direct_url}")
            url = str(direct_url.get("url", ""))
            if url and not _direct_url_references_wheel(
                url, manifest["wheel"]["filename"]
            ):
                errors.append(f"vllm direct_url does not reference the locked wheel: {url}")
        except (TypeError, ValueError) as exc:
            errors.append(f"invalid vllm direct_url.json: {exc}")

    for relative_path, expected_hash in manifest["installed_file_sha256"].items():
        installed_path = distribution.locate_file(relative_path)
        if not installed_path.is_file():
            errors.append(f"installed vllm file is missing: {installed_path}")
            continue
        actual_hash = _sha256_file(installed_path)
        if actual_hash != expected_hash:
            errors.append(
                f"installed file hash mismatch: {relative_path} actual={actual_hash} expected={expected_hash}"
            )

    extension_spec = importlib.util.find_spec("vllm._C")
    if extension_spec is None or extension_spec.origin is None:
        errors.append("vllm._C extension cannot be resolved")
        return
    result["vllm_extension"] = extension_spec.origin
    try:
        import vllm._C  # noqa: F401
    except Exception as exc:
        errors.append(f"failed to load vllm._C ABI: {type(exc).__name__}: {exc}")


def _check_glibc(errors: list[str], minimum: str) -> None:
    libc_name, libc_version = platform.libc_ver()
    if libc_name != "glibc":
        errors.append(f"unsupported libc: {libc_name or 'unknown'} {libc_version}")
        return
    actual = tuple(int(part) for part in libc_version.split("."))
    required = tuple(int(part) for part in minimum.split("."))
    if actual < required:
        errors.append(f"glibc is too old: actual={libc_version} minimum={minimum}")


def _direct_url_references_wheel(url: str, wheel_filename: str) -> bool:
    parsed = urlparse(url)
    return Path(unquote(parsed.path)).name == wheel_filename


def _check_equal(errors: list[str], label: str, actual: object, expected: object) -> None:
    if actual != expected:
        errors.append(f"{label} mismatch: actual={actual!r} expected={expected!r}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
