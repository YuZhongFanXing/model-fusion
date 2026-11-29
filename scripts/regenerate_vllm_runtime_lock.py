#!/usr/bin/env python3
"""Regenerate configs/locks/vllm-runtime.json from the ACTUAL installed
state after a wheel-only install: version, wheel identity, per-file hashes
(keys preserved from the previous manifest; files that vanished are dropped
and reported, never silently kept stale)."""
import hashlib
import json
import sys
from pathlib import Path
from importlib import metadata

ROOT = Path("/root/my_project/phase3-code/jmuse-fusion")
MANIFEST = ROOT / "configs/locks/vllm-runtime.json"
wheel_path = Path(sys.argv[1]).resolve()

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = json.loads(MANIFEST.read_text())
version = metadata.version("vllm")
import vllm  # noqa: E402
# manifest keys are "vllm/..." relative to site-packages
sp = Path(vllm.__file__).resolve().parent.parent

def wheel_tag(path: Path) -> str:
    # the WHEEL metadata is the single source of truth for the tag;
    # filename-splitting mis-parses ordinary (non-repacked) names
    import zipfile
    with zipfile.ZipFile(path) as zf:
        for n in zf.namelist():
            if n.endswith(".dist-info/WHEEL"):
                for line in zf.read(n).decode().splitlines():
                    if line.startswith("Tag: "):
                        return line[5:].strip()
    raise SystemExit(f"wheel {path.name} has no Tag in WHEEL metadata")


manifest["packages"]["vllm"] = version
manifest["wheel"] = {
    "filename": wheel_path.name,
    "sha256": sha256(wheel_path),
    "tag": wheel_tag(wheel_path),
}
fresh = {}
missing = []
for rel in manifest["installed_file_sha256"]:
    target = sp / rel
    if target.is_file():
        fresh[rel] = sha256(target)
    else:
        missing.append(rel)
# keep files that exist; report vanished ones loudly
manifest["installed_file_sha256"] = fresh
MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
print(f"manifest updated: vllm={version} wheel={wheel_path.name}")
if missing:
    print("VANISHED (removed from manifest):", missing)
