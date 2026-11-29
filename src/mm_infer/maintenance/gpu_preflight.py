from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuRequirement:
    label: str
    device: str
    required_fraction: float


@dataclass(frozen=True)
class ProbeResult:
    free_bytes: int
    total_bytes: int
    device_name: str


def parse_requirement(value: str) -> GpuRequirement:
    parts = value.split("|")
    if len(parts) != 3 or not all(parts):
        raise ValueError("requirement must use LABEL|CUDA_DEVICE|FRACTION")
    label, device, fraction_text = parts
    if "," in device:
        raise ValueError("preflight requires one CUDA device identifier per entry")
    try:
        fraction = float(fraction_text)
    except ValueError as exc:
        raise ValueError(f"invalid GPU memory fraction: {fraction_text}") from exc
    if not 0.0 < fraction <= 1.0:
        raise ValueError("GPU memory fraction must be in (0, 1]")
    return GpuRequirement(label=label, device=device, required_fraction=fraction)


def aggregate_requirements(
    requirements: list[GpuRequirement],
) -> dict[str, GpuRequirement]:
    aggregated: dict[str, GpuRequirement] = {}
    for requirement in requirements:
        existing = aggregated.get(requirement.device)
        if existing is None:
            aggregated[requirement.device] = requirement
            continue
        aggregated[requirement.device] = GpuRequirement(
            label=f"{existing.label}+{requirement.label}",
            device=requirement.device,
            required_fraction=(
                existing.required_fraction + requirement.required_fraction
            ),
        )
    return aggregated


def validate_probe(
    requirement: GpuRequirement,
    probe: ProbeResult,
) -> list[str]:
    if probe.total_bytes <= 0:
        return [f"{requirement.label} device {requirement.device} reported zero memory"]
    free_fraction = probe.free_bytes / probe.total_bytes
    if free_fraction + 1e-9 < requirement.required_fraction:
        return [
            f"{requirement.label} device {requirement.device} requires "
            f"{requirement.required_fraction:.1%} free but has {free_fraction:.1%}"
        ]
    return []


def _probe_current_device() -> ProbeResult:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA device is not available")
    torch.cuda.init()
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    return ProbeResult(
        free_bytes=int(free_bytes),
        total_bytes=int(total_bytes),
        device_name=torch.cuda.get_device_name(0),
    )


def probe_device(device: str) -> ProbeResult:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = device
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "mm_infer.maintenance.gpu_preflight",
            "--probe-current",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip().splitlines()
        message = detail[-1] if detail else "CUDA probe failed"
        raise RuntimeError(message)
    payload = json.loads(completed.stdout)
    return ProbeResult(
        free_bytes=int(payload["free_bytes"]),
        total_bytes=int(payload["total_bytes"]),
        device_name=str(payload["device_name"]),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate configured CUDA devices before starting mm-infer."
    )
    parser.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="LABEL|CUDA_DEVICE|FRACTION",
    )
    parser.add_argument("--probe-current", action="store_true", help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.probe_current:
        try:
            result = _probe_current_device()
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps(result.__dict__, sort_keys=True))
        return 0

    try:
        requirements = [parse_requirement(value) for value in args.require]
        aggregated = aggregate_requirements(requirements)
    except ValueError as exc:
        print(f"GPU preflight configuration error: {exc}", file=sys.stderr)
        return 2
    if not aggregated:
        print("GPU preflight configuration error: no devices configured", file=sys.stderr)
        return 2
    failed = False
    for requirement in aggregated.values():
        try:
            probe = probe_device(requirement.device)
        except Exception as exc:
            print(
                f"GPU preflight failed for {requirement.label} "
                f"({requirement.device}): {exc}",
                file=sys.stderr,
            )
            failed = True
            continue
        errors = validate_probe(requirement, probe)
        if errors:
            for error in errors:
                print(f"GPU preflight failed: {error}", file=sys.stderr)
            failed = True
            continue
        print(
            f"GPU preflight ok: {requirement.label} device={requirement.device} "
            f"name={probe.device_name} free={probe.free_bytes / (1024**3):.1f}GiB "
            f"total={probe.total_bytes / (1024**3):.1f}GiB"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
