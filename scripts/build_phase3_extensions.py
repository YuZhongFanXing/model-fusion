#!/usr/bin/env python3
"""Build the Phase 3 attachment extensions for the active Python runtime."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sysconfig

import torch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--component",
        choices=("all", "fastcommit", "fmgate"),
        default="all",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    attachment = repo / "tokenizer_assets" / "phase3_scripts"
    python_include = Path(sysconfig.get_paths()["include"])
    extension_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    torch_include = Path(torch.__file__).resolve().parent / "include"
    common = [
        "c++",
        "-std=c++17",
        "-O3",
        "-march=native",
        "-shared",
        "-fPIC",
        f"-I{python_include}",
        f"-I{torch_include}",
    ]
    if args.component in ("all", "fastcommit"):
        subprocess.run(
            common
            + [
                str(attachment / "fastcommit.cpp"),
                "-o",
                str(attachment / f"fastcommit{extension_suffix}"),
            ],
            check=True,
        )
    if args.component in ("all", "fmgate"):
        sdsl = repo / "models" / "build-inputs" / "sdsl-lite" / "inst"
        subprocess.run(
            common
            + [
                f"-I{sdsl / 'include'}",
                str(attachment / "revfm" / "fmgate.cpp"),
                "-o",
                str(attachment / "revfm" / f"fmgate{extension_suffix}"),
                f"-L{sdsl / 'lib'}",
                "-lsdsl",
                "-ldivsufsort",
                "-ldivsufsort64",
                "-pthread",
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
