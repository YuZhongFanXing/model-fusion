from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROTO_DIR = PROJECT_ROOT / "proto"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "src" / "mm_infer" / "grpc" / "generated"
PROTO_FILES = ("control_plane.proto", "domain_data_plane.proto")
GENERATED_FILES = tuple(
    file_name
    for stem in ("control_plane", "domain_data_plane")
    for file_name in (f"{stem}_pb2.py", f"{stem}_pb2_grpc.py")
)


def generate_proto(
    *,
    proto_dir: Path = DEFAULT_PROTO_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    check: bool = False,
) -> tuple[list[str], dict[str, object]]:
    with tempfile.TemporaryDirectory(prefix="mm-infer-proto-") as temp_dir:
        temporary_output = Path(temp_dir)
        command = [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"-I{proto_dir}",
            f"--python_out={temporary_output}",
            f"--grpc_python_out={temporary_output}",
            *(str(proto_dir / name) for name in PROTO_FILES),
        ]
        completed = subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip()
            return [f"protobuf generation failed: {message}"], _result(command)

        errors = _make_package_imports_relative(temporary_output)
        if errors:
            return errors, _result(command)
        if check:
            for name in GENERATED_FILES:
                generated = temporary_output / name
                checked_in = output_dir / name
                if not checked_in.is_file():
                    errors.append(f"checked-in generated file is missing: {checked_in}")
                elif generated.read_bytes() != checked_in.read_bytes():
                    errors.append(f"generated protobuf file has drifted: {checked_in}")
        else:
            output_dir.mkdir(parents=True, exist_ok=True)
            for name in GENERATED_FILES:
                shutil.copyfile(temporary_output / name, output_dir / name)
    return errors, _result(command)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify the checked-in mm-infer protobuf modules"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Generate in a temporary directory and fail if checked-in files differ.",
    )
    parser.add_argument("--proto-dir", type=Path, default=DEFAULT_PROTO_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    errors, result = generate_proto(
        proto_dir=args.proto_dir,
        output_dir=args.output_dir,
        check=args.check,
    )
    result.update({"ok": not errors, "check": args.check, "errors": errors})
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


def _make_package_imports_relative(output_dir: Path) -> list[str]:
    errors: list[str] = []
    for stem in ("control_plane", "domain_data_plane"):
        path = output_dir / f"{stem}_pb2_grpc.py"
        absolute_import = f"import {stem}_pb2 as"
        relative_import = f"from . import {stem}_pb2 as"
        source = path.read_text(encoding="utf-8")
        if absolute_import not in source:
            errors.append(f"generated gRPC import pattern changed: {path.name}")
            continue
        path.write_text(
            source.replace(absolute_import, relative_import, 1),
            encoding="utf-8",
        )
    return errors


def _result(command: list[str]) -> dict[str, object]:
    versions = {}
    for distribution in ("grpcio-tools", "grpcio", "protobuf"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "missing"
    return {
        "command": command,
        "proto_files": list(PROTO_FILES),
        "generated_files": list(GENERATED_FILES),
        "versions": versions,
    }


if __name__ == "__main__":
    raise SystemExit(main())
