"""Linux service ownership for start/stop scripts; never trust a bare PID.

Each service has a .pid plus a .pid.json identity record. Live leaders allow
discovery of their process group; after a leader exits only previously recorded
members are eligible for cleanup. Signals use pidfds to avoid PID reuse races.
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict, dataclass
import hashlib
import json
import os
import platform
from pathlib import Path
import signal
import subprocess
import sys
import time


@dataclass(frozen=True)
class Identity:
    pid: int
    start_ticks: int
    pgid: int
    sid: int
    boot_id: str


def identity(pid: int) -> Identity | None:
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return Identity(pid, int(fields[19]), int(fields[2]), int(fields[3]),
                        Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except (FileNotFoundError, ProcessLookupError):
        return None


def fingerprint(config: Path) -> str:
    return hashlib.sha256(str(Path.cwd().resolve()).encode() + b'\0' + config.read_bytes()).hexdigest()


def metadata_path(pid_file: Path) -> Path:
    return pid_file.with_suffix(pid_file.suffix + '.json')


def read_record(pid_file: Path) -> dict | None:
    if not pid_file.exists():
        return None
    pid = int(pid_file.read_text().strip())
    path = metadata_path(pid_file)
    if not path.exists():
        if identity(pid) is not None:
            raise RuntimeError(f'{pid_file}: live PID without ownership metadata; inspect manually')
        return None
    record = json.loads(path.read_text())
    if record['leader']['pid'] != pid:
        raise RuntimeError(f'{pid_file}: PID/metadata mismatch; refusing service operation')
    return record


def matches(raw: dict) -> bool:
    return identity(raw['pid']) == Identity(**raw)


def members(record: dict) -> list[dict]:
    leader = record['leader']
    owned = {raw['pid']: raw for raw in record['members'] if matches(raw)}
    if matches(leader) or owned:
        for entry in Path('/proc').iterdir():
            if entry.name.isdigit():
                current = identity(int(entry.name))
                if (current is not None and current.pgid == leader['pgid']
                        and current.sid == leader['sid'] and current.boot_id == leader['boot_id']
                        and current.start_ticks >= leader['start_ticks']):
                    owned[current.pid] = asdict(current)
    return list(owned.values())


def save(pid_file: Path, record: dict) -> None:
    target = metadata_path(pid_file)
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(target)


def validate_runtime(runtime_dir: Path, config: Path) -> None:
    expected = fingerprint(config)
    for pid_file in runtime_dir.glob('*.pid'):
        record = read_record(pid_file)
        if record is None:
            continue
        if identity(record['leader']['pid']) is not None and not matches(record['leader']):
            raise RuntimeError(f'{pid_file}: PID was reused; stop stale records before starting')
        active = members(record)
        if active and record['config_fingerprint'] != expected:
            raise RuntimeError(f'{pid_file}: configuration changed; stop the existing stack before restarting')
        if active and not matches(record['leader']):
            raise RuntimeError(f'{pid_file}: orphaned service workers; run stop.sh before restarting')


def launch(pid_file: Path, config: Path, log_file: Path, command: list[str]) -> subprocess.Popen:
    # Check kernel support before launching a service we could not safely stop.
    probe = open_pidfd(os.getpid())
    try:
        send_pidfd(probe, 0)
    finally:
        os.close(probe)
    record = read_record(pid_file)
    if record is not None and members(record):
        raise RuntimeError(f'{pid_file}: service already has live processes')
    with log_file.open('ab') as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=log, start_new_session=True, close_fds=True)
    try:
        current = identity(process.pid)
        if current is None or current.pgid != process.pid or current.sid != process.pid:
            raise RuntimeError('service exited before ownership could be recorded')
        raw = asdict(current)
        record = {'leader': raw, 'members': [raw], 'config_fingerprint': fingerprint(config)}
        save(pid_file, record)
        pid_file.write_text(f'{process.pid}\n')
    except BaseException:
        process.terminate()
        process.wait(timeout=5)
        raise
    return process


def _linux_syscall(number: int, *args) -> int:
    # Portable CPython builds may omit pidfd wrappers even on supported kernels.
    if platform.machine() not in ('x86_64', 'aarch64'):
        raise RuntimeError('pidfd wrappers unavailable on this architecture')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *args)
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return int(result)


def open_pidfd(pid: int) -> int:
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid)
    return _linux_syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))


def send_pidfd(fd: int, signum: int) -> None:
    if hasattr(signal, 'pidfd_send_signal'):
        signal.pidfd_send_signal(fd, signum)
    else:
        _linux_syscall(424, ctypes.c_int(fd), ctypes.c_int(signum),
                       ctypes.c_void_p(), ctypes.c_uint(0))


def signal_owned(raw: dict, signum: int) -> None:
    if not matches(raw):
        return
    try:
        fd = open_pidfd(raw['pid'])
    except OSError as exc:
        if not matches(raw):
            return  # The service can finish between enumeration and pidfd_open.
        raise RuntimeError(f"pidfd_open failed for owned PID {raw['pid']}: {exc}") from exc
    try:
        if matches(raw):
            send_pidfd(fd, signum)
    except OSError as exc:
        if matches(raw):
            raise RuntimeError(f"pidfd signal {signum} failed for owned PID {raw['pid']}: {exc}") from exc
    finally:
        os.close(fd)


def stop(pid_file: Path, grace_s: float = 5) -> None:
    record = read_record(pid_file)
    if record is not None:
        owned = members(record)
        # The leader receives TERM first, allowing normal service cleanup.
        for raw in owned:
            signal_owned(raw, signal.SIGTERM)
        deadline = time.monotonic() + grace_s
        while any(matches(raw) for raw in owned) and time.monotonic() < deadline:
            time.sleep(0.1)
        for raw in owned:
            signal_owned(raw, signal.SIGKILL)
        deadline = time.monotonic() + 5
        while any(matches(raw) for raw in owned) and time.monotonic() < deadline:
            time.sleep(0.1)
        if any(matches(raw) for raw in owned):
            raise RuntimeError(f'{pid_file}: owned processes did not stop; metadata retained')
    pid_file.unlink(missing_ok=True)
    metadata_path(pid_file).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('validate', 'launch', 'is-running', 'refresh', 'stop'))
    parser.add_argument('--pid-file', type=Path)
    parser.add_argument('--runtime-dir', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--log-file', type=Path)
    args, command = parser.parse_known_args()
    try:
        if args.action == 'validate':
            validate_runtime(args.runtime_dir, args.config)
        elif args.action == 'launch':
            process = launch(args.pid_file, args.config, args.log_file,
                             command[1:] if command[:1] == ['--'] else command)
        elif args.action == 'stop':
            stop(args.pid_file)
        else:
            record = read_record(args.pid_file)
            if record is None or not matches(record['leader']):
                return 1
            if args.action == 'refresh':
                record['members'] = members(record)
                save(args.pid_file, record)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f'service ownership error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
