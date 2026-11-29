"""Reproduce project DSX patches in an isolated source/build directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('models/dsx'))
    parser.add_argument('--output', type=Path, default=Path('var/build/dsx-agent'))
    parser.add_argument('--cargo', default='.cache/cargo/bin/cargo')
    parser.add_argument('--nvcc', default='/usr/local/cuda-12.6/bin/nvcc')
    parser.add_argument('--wrapper', type=Path, default=Path('var/runtime/dsx-validation/bin/dsx-agent-worker'))
    parser.add_argument('--check', action='store_true', help='Verify the recorded build and patch identities without rebuilding')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    patch_dir = root / 'patches/dsx'
    manifest = json.loads((patch_dir / 'manifest.json').read_text())
    for name, digest in manifest['base_files'].items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'DSX source identity mismatch: {name}')
    for patch in manifest['patches']:
        if hashlib.sha256((patch_dir / patch['file']).read_bytes()).hexdigest() != patch['sha256']:
            raise ValueError(f'DSX patch identity mismatch: {patch["file"]}')
    binary = args.output.resolve() / 'target/release/main-forward-worker'
    identity = args.output / 'build-identity.json'
    if args.check:
        recorded = json.loads(identity.read_text())
        if (recorded['sha256'] != hashlib.sha256(binary.read_bytes()).hexdigest()
                or recorded['manifest_sha256'] != hashlib.sha256((patch_dir / 'manifest.json').read_bytes()).hexdigest()):
            raise ValueError('DSX build identity mismatch; rebuild the patched worker')
        print(json.dumps(recorded, indent=2))
        return
    source = args.output.resolve() / 'source'
    if source == args.source.resolve() or args.source.resolve() in source.parents:
        raise ValueError('build output must be outside the original source')
    shutil.copytree(args.source, source, dirs_exist_ok=True, ignore=shutil.ignore_patterns('target', '.git'))
    for patch in manifest['patches']:
        subprocess.run(['patch', '--batch', '-p1', '-i', str(patch_dir / patch['file'])], cwd=source, check=True)
    env = {**os.environ, 'NVCC': str(Path(args.nvcc).resolve()), 'CUDA_ARCHS': '80',
           'CARGO_TARGET_DIR': str(args.output.resolve() / 'target')}
    for variable, directory in [('RUSTUP_HOME', '.cache/rustup'), ('CARGO_HOME', '.cache/cargo')]:
        if (root / directory).exists():
            env.setdefault(variable, str(root / directory))
    # rustup dispatches by argv[0]; resolving cargo's symlink changes its name.
    subprocess.run([str(Path(args.cargo).absolute()), 'build', '--locked', '--manifest-path', str(source / 'Cargo.toml'),
                    '-p', 'dsx', '--bin', 'main-forward-worker', '--release', '--features', 'cuda'], env=env, check=True)
    loader = root / 'var/lib/server182/ld-linux-x86-64.so.2'
    libraries = ':'.join(str(root / p) for p in ('var/lib/server182',
        '.venv/lib/python3.12/site-packages/nvidia/cublas/lib',
        '.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib'))
    args.wrapper.parent.mkdir(parents=True, exist_ok=True)
    args.wrapper.write_text('#!/bin/bash\nexec ' + ' '.join(shlex.quote(s) for s in
        (str(loader), '--library-path', libraries, str(binary))) + ' "$@"\n')
    args.wrapper.chmod(0o755)
    report = {'binary': str(binary), 'sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
              'manifest_sha256': hashlib.sha256((patch_dir / 'manifest.json').read_bytes()).hexdigest(),
              'cuda_archs': '80'}
    identity.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
