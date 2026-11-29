#!/usr/bin/env python3
"""Download a Hugging Face model with aria2c resume and stall detection."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import list_repo_files


STALL_TIMEOUT_S = 180
MAX_ATTEMPTS = 8
MAX_GLOBAL_FAILURES = 15
ARIA2_OPTIONS = [
    "--continue=true",
    "--max-connection-per-server=8",
    "--min-split-size=10M",
    "--split=8",
    "--timeout=120",
    "--connect-timeout=30",
    "--max-tries=0",
    "--retry-wait=10",
    "--max-file-not-found=3",
    "--auto-file-renaming=false",
    "--allow-overwrite=false",
    "--console-log-level=error",
    "--summary-interval=0",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face model through aria2c."
    )
    parser.add_argument("repo_id", nargs="?", default="Qwen/Qwen3.6-35B-A3B-FP8")
    parser.add_argument("output_dir", nargs="?")
    args = parser.parse_args()

    output_dir = Path(args.output_dir or f"models/{args.repo_id.split('/')[-1]}")
    output_dir.mkdir(parents=True, exist_ok=True)
    state_file = output_dir / ".download_state.json"
    options = list(ARIA2_OPTIONS)
    token = os.environ.get("HF_TOKEN", "")
    if token:
        options.append(f"--header=Authorization: Bearer {token}")

    files = list_repo_files(args.repo_id)
    print(f"Repo: {args.repo_id}")
    print(f"Total files on remote: {len(files)}")
    completed = _load_state(state_file)
    if completed:
        print(f"Resuming: {len(completed)} files already done")
    pending = [
        name
        for name in files
        if name not in completed or not (output_dir / name).exists()
    ]
    if not pending:
        print("All files already downloaded.")
        state_file.unlink(missing_ok=True)
        return 0

    started_at = time.time()
    print(f"Remaining: {len(pending)} files\n")
    threading.Thread(
        target=_report_progress,
        args=(completed, pending, len(files), started_at),
        daemon=True,
    ).start()

    failures = 0
    for name in list(pending):
        target = output_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if _download_one(args.repo_id, name, target, output_dir, options):
            completed[name] = target.stat().st_size
            state_file.write_text(json.dumps(completed), encoding="utf-8")
        else:
            failures += 1
            print(f"  X FAILED after {MAX_ATTEMPTS} attempts")
            if failures > MAX_GLOBAL_FAILURES:
                print(f"Too many failures ({failures}), aborting.")
                return 1
        pending.remove(name)

    elapsed_min = (time.time() - started_at) / 60
    print(f"\nDONE: {len(completed)}/{len(files)} files, {elapsed_min:.1f} min")
    print(f"Output: {output_dir}")
    state_file.unlink(missing_ok=True)
    return 0


def _load_state(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _report_progress(
    completed: dict[str, int], pending: list[str], total: int, started_at: float
) -> None:
    while True:
        time.sleep(60)
        elapsed = time.time() - started_at
        done = len(completed)
        remaining = max(0, total - done)
        eta = remaining / (done / elapsed) / 60 if done and elapsed else 0
        print(
            f"\n[PROGRESS] {done}/{total} files | {remaining} left | "
            f"elapsed: {elapsed / 60:.1f} min | ETA: {eta:.1f} min",
            flush=True,
        )
        print(f"[DONE] {list(completed)[-3:]}", flush=True)
        print(f"[PENDING] {pending[:3]}", flush=True)


def _download_one(
    repo_id: str,
    name: str,
    target: Path,
    output_dir: Path,
    options: list[str],
) -> bool:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{name}"
    print(f"[{name}]", flush=True)
    command = ["aria2c", *options, f"--dir={output_dir}", f"--out={name}", url]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            started_at = last_output_at = time.time()
            while process.poll() is None:
                line = process.stdout.readline() if process.stdout else ""
                now = time.time()
                if line:
                    last_output_at = now
                if now - last_output_at > STALL_TIMEOUT_S:
                    process.kill()
                    process.wait()
                    raise TimeoutError(f"download stalled for {STALL_TIMEOUT_S}s")
                time.sleep(0.3)
            if process.wait() == 0 and target.is_file() and target.stat().st_size > 0:
                elapsed = time.time() - started_at
                speed = target.stat().st_size / max(elapsed, 0.001) / 1e6
                print(f"  OK ({target.stat().st_size / 1e9:.2f} GB, {speed:.1f} MB/s)")
                return True
        except (OSError, TimeoutError) as exc:
            print(f"  ERROR: {exc}")
        if attempt < MAX_ATTEMPTS:
            wait_s = min(5 * attempt, 60)
            print(f"  Retry {attempt + 1}/{MAX_ATTEMPTS} in {wait_s}s...")
            time.sleep(wait_s)
    return False


if __name__ == "__main__":
    raise SystemExit(main())
