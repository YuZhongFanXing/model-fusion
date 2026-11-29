#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

BINARY_PATHS = (
    "vllm/_C.abi3.so",
    "vllm/_C_stable_libtorch.abi3.so",
    "vllm/_moe_C.abi3.so",
    "vllm/_flashmla_C.abi3.so",
    "vllm/_flashmla_extension_C.abi3.so",
    "vllm/cumem_allocator.abi3.so",
    "vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so",
    "vllm/vllm_flash_attn/_vllm_fa3_C.abi3.so",
    "vllm/third_party/deep_gemm/_C.cpython-312-x86_64-linux-gnu.so",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replace vLLM wheel extensions with a validated compatible build"
    )
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--binary-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--platform-tag", default="linux_x86_64")
    args = parser.parse_args()

    wheel = args.wheel.resolve()
    binary_root = args.binary_root.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_name = _output_name(wheel.name, args.platform_tag)
    output_wheel = args.output_dir.resolve() / output_name
    if output_wheel.exists():
        raise SystemExit(f"output already exists: {output_wheel}")

    with tempfile.TemporaryDirectory(prefix="mm-infer-vllm-repack.") as temp:
        tree = Path(temp) / "wheel"
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(tree)

        for relative in BINARY_PATHS:
            source = binary_root / relative
            target = tree / relative
            if not source.is_file():
                raise SystemExit(f"compatible binary is missing: {source}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

        dist_info = _single_path(tree.glob("*.dist-info"), "dist-info directory")
        wheel_metadata = dist_info / "WHEEL"
        lines = wheel_metadata.read_text(encoding="utf-8").splitlines()
        lines = [
            f"Tag: cp312-cp312-{args.platform_tag}" if line.startswith("Tag: ") else line
            for line in lines
        ]
        wheel_metadata.write_text("\n".join(lines) + "\n", encoding="utf-8")

        _write_record(tree, dist_info / "RECORD")
        with zipfile.ZipFile(
            output_wheel, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for path in sorted(tree.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(tree).as_posix())

    digest = _sha256(output_wheel)
    (output_wheel.parent / f"{output_name}.sha256").write_text(
        f"{digest}  {output_name}\n", encoding="ascii"
    )
    (output_wheel.parent / f"{output_name}.build-info").write_text(
        "\n".join(
            [
                "binary_provenance=validated local build from vLLM 92879e12ba130e12bcc2728939eba86b2644122f",
                f"binary_root={binary_root}",
                f"source_wheel={wheel}",
                f"platform_tag={args.platform_tag}",
                f"sha256={digest}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wheel={output_wheel}")
    print(f"sha256={digest}")
    return 0


def _output_name(wheel_name: str, platform_tag: str) -> str:
    if not wheel_name.endswith(".whl"):
        raise SystemExit(f"not a wheel filename: {wheel_name}")
    stem = wheel_name[:-4]
    parts = stem.rsplit("-", 3)
    if len(parts) != 4:
        raise SystemExit(f"unexpected wheel filename: {wheel_name}")
    return f"{parts[0]}-{parts[1]}-{parts[2]}-{platform_tag}.whl"


def _write_record(tree: Path, record_path: Path) -> None:
    rows: list[tuple[str, str, str]] = []
    for path in sorted(tree.rglob("*")):
        if not path.is_file() or path == record_path:
            continue
        relative = path.relative_to(tree).as_posix()
        digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
        rows.append((relative, f"sha256={digest.rstrip(b'=').decode('ascii')}", str(path.stat().st_size)))
    rows.append((record_path.relative_to(tree).as_posix(), "", ""))
    with record_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)


def _single_path(paths: object, label: str) -> Path:
    matches = list(paths)
    if len(matches) != 1:
        raise SystemExit(f"expected one {label}, found {matches}")
    return matches[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
