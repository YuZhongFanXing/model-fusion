"""Select the archive for the manifest while start.sh holds its lifecycle lock."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import stat
import tarfile
import uuid


def _link(path, target):
    tmp = path.with_name(f".{path.name}-{uuid.uuid4().hex}")
    tmp.symlink_to(target)
    os.replace(tmp, path)


def snapshot(run, output):
    """Export each regular log through its observed length while writers continue."""
    run = run.resolve(strict=True)
    if not (run / "manifest.json").is_file():
        raise ValueError("expected a run archive containing manifest.json")
    if output.resolve().is_relative_to(run):
        raise ValueError("choose an output path outside the live run")
    temp = output.with_name(f".{output.name}.{uuid.uuid4().hex}")
    try:
        with os.fdopen(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as target:
            with tarfile.open(fileobj=target, mode="w:gz") as bundle:
                for path in sorted(run.iterdir()):
                    if path.suffix not in {".json", ".log", ".jsonl", ".txt"} or not stat.S_ISREG(path.lstat().st_mode):
                        continue
                    with path.open("rb") as source:
                        info = bundle.gettarinfo(fileobj=source, arcname=f"{run.name}/{path.name}")
                        info.mode = 0o600
                        bundle.addfile(info, source)
        os.link(temp, output)  # Publish a complete bundle, preserving any existing export.
    finally:
        temp.unlink(missing_ok=True)


def prepare(trace, runtime, config, *, reuse=False, domain=None):
    trace, runtime = trace.resolve(), runtime.resolve()
    runs = trace / "runs"
    runs.mkdir(mode=0o700, parents=True, exist_ok=True)
    current = trace / "current"
    if reuse and current.is_symlink():
        run = current.resolve(strict=True)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run = runs / f"{stamp}-{uuid.uuid4().hex[:12]}"
        run.mkdir(mode=0o700)
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        manifest = {"schema_version": 1, "run_id": run.name, "git_revision": revision.stdout.strip(),
                    "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()}
        root = Path(__file__).resolve().parents[3]
        manifest["dirty"] = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                                capture_output=True, text=True).stdout.strip())
        manifest["file_sha256"] = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                   for name in ("configs/baseline.env.sh", "configs/locks/vllm-runtime.json",
                                                "var/build/dsx-agent/build-identity.json") if (root / name).is_file()}
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sources = [trace / "main-trace.jsonl", trace / "main-important.log.txt"]
    sources.extend(runtime / name for name in ("gateway.log", "control-plane.log", "main.log"))
    if domain:
        sources.append(runtime / f"domain-{domain}.log")
    legacy = runs / ("legacy-" + run.name)
    for source in sources:
        target = run / source.name
        if source.is_symlink() and source.resolve() == target:
            continue
        if source.is_file() and not source.is_symlink():
            if reuse:
                os.link(source, target)
            else:
                legacy.mkdir(mode=0o700, exist_ok=True)
                shutil.move(source, legacy / source.name)
        target.touch(mode=0o600, exist_ok=True)
        _link(source, target)
    _link(current, run)
    return run


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["snapshot"]:
        parser = argparse.ArgumentParser(description=snapshot.__doc__)
        parser.add_argument("--run", type=Path, default=Path("var/trace/baseline/current"))
        parser.add_argument("output", type=Path)
        args = parser.parse_args(sys.argv[2:])
        snapshot(args.run, args.output)
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("trace", "runtime", "config"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--domain")
    args = parser.parse_args()
    print(prepare(**vars(args)))
