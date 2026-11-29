"""One-shot deployment workaround for the imported DSX thread affinity bug.

Only inspect descendants of the supplied experiment PID and the exact imported
DSX executable. Does not change model computation or rebuild the worker.
"""
import argparse
import json
import os
from pathlib import Path
import time

import psutil


def owned_workers(owner, tracked, binary):
    """Retain proven descendants when the short-lived startup shell exits."""
    try:
        for process in owner.children(recursive=True):
            if binary in process.cmdline():
                tracked[process.pid] = process
    except psutil.NoSuchProcess:
        pass
    live = []
    for process in tracked.values():
        try:
            # psutil also checks creation time, preventing PID reuse.
            if process.is_running() and binary in process.cmdline():
                live.append(process)
        except psutil.NoSuchProcess:
            pass
    return live


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, help="Exact DSX executable path for a locally rebuilt worker")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    binary = str((args.binary or root / "models/dsx/target/release/main-forward-worker").resolve())
    owner = psutil.Process(args.parent)
    allowed = set(os.sched_getaffinity(0))
    if not set(range(17)).issubset(allowed):
        raise SystemExit("This measured placement requires CPUs 0 through 16")
    deadline = time.monotonic() + 900
    tracked = {}
    while time.monotonic() < deadline:
        workers = owned_workers(owner, tracked, binary)
        if not owner.is_running() and not workers:
            raise SystemExit("Experiment parent exited before worker was ready")
        for process in workers:
            try:
                if binary not in process.cmdline():
                    continue
                threads = [(int(t.name), (t / "comm").read_text().strip())
                           for t in Path(f"/proc/{process.pid}/task").iterdir()]
                names = {name for _, name in threads}
                if not {"cpu-experts", *(f"cpu-exp-{i}" for i in range(14))}.issubset(names):
                    continue
                changes = []
                for tid, name in threads:
                    if name == "cpu-experts":
                        target = {16}
                    elif name.startswith("cpu-exp-"):
                        target = {int(name.rsplit("-", 1)[1])}
                    else:
                        continue
                    if not target.issubset(allowed) or 14 in target:
                        raise RuntimeError(f"Unexpected expert CPU target: {target}")
                    before = sorted(os.sched_getaffinity(tid))
                    os.sched_setaffinity(tid, target)
                    after = sorted(os.sched_getaffinity(tid))
                    assert set(after) == target
                    changes.append(dict(tid=tid, name=name, before=before, after=after))
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(dict(time=time.time(), pid=process.pid,
                                                       changes=changes), indent=2) + "\n")
                print(f"DSX affinity corrected for owned PID {process.pid}", flush=True)
                raise SystemExit(0)
            except (psutil.NoSuchProcess, FileNotFoundError):
                continue
        time.sleep(0.25)
    raise SystemExit("Timed out waiting for DSX expert threads")


if __name__ == "__main__":
    main()
