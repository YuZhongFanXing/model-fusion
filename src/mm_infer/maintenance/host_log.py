"""Collect GPU samples and kernel faults independently of the inference processes."""
import csv
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time


GPU_FIELDS = ("index", "uuid", "pci.bus_id", "driver_version", "memory.used", "memory.total",
              "utilization.gpu", "temperature.gpu", "ecc.errors.uncorrected.volatile.total")
KERNEL_LINE = re.compile(r"^\[\s*(\d+\.\d+)\]\s*(.*)")
FAULT = re.compile(r"\b(?:NVRM|nvidia|Xid|oom-kill|Out of memory: Killed process|segfault at)\b", re.I)


def kernel_faults(output, after):
    """Use kernel time as a cursor. Multiple lines can share a timestamp."""
    newest = after
    faults = []
    for line in output.splitlines():
        match = KERNEL_LINE.match(line)
        if match:
            stamp = float(match[1])
            if stamp >= after:
                newest = max(newest, stamp)
                if FAULT.search(match[2]):
                    faults.append((stamp, match[2]))
    return newest, faults


def capture(command):
    return subprocess.run(command, capture_output=True, text=True, errors="replace",
                          check=True, timeout=4).stdout


def main():
    run = Path(os.environ["MM_INFER_LOG_RUN_DIR"])
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    # dmesg -S reads the kernel ring even in containers with a console at /dev/kmsg.
    boot_epoch = time.time() - time.monotonic()
    cursor = time.monotonic()
    seen_at_cursor = []
    availability = {}
    with (run / "host.jsonl").open("a", buffering=1) as log:
        def write(name, **fields):
            print(json.dumps(dict(ts_s=time.time(), run_id=run.name, event=name, **fields),
                             separators=(",", ":")), file=log)

        def source_state(name, error=None):
            if name not in availability or availability[name] != error:
                write("collector_source", source=name, available=error is None, error=error)
                availability[name] = error

        write("collector_started", pid=os.getpid(), interval_s=5)
        while not stopped.is_set():
            try:
                output = capture(["dmesg", "-S", "--color=never"])
                newest, faults = kernel_faults(output, cursor)
                remaining = seen_at_cursor.copy()
                for stamp, message in faults:
                    if stamp == cursor and message in remaining:
                        remaining.remove(message)
                        continue
                    write("kernel_fault", kernel_ts_s=stamp, occurred_ts_s=boot_epoch + stamp,
                          message=message)
                seen_at_cursor = [msg for stamp, msg in faults if stamp == newest]
                cursor = newest
                source_state("dmesg")
            except (OSError, subprocess.SubprocessError) as exc:
                source_state("dmesg", type(exc).__name__)
            try:
                output = capture(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
                                  "--format=csv,noheader,nounits"])
                devices = [dict(zip(GPU_FIELDS, row, strict=True)) for row in
                           csv.reader(output.splitlines(), skipinitialspace=True) if row]
                write("gpu_sample", devices=devices)
                source_state("nvidia-smi")
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                source_state("nvidia-smi", type(exc).__name__)
            stopped.wait(5)
        write("collector_stopped")


if __name__ == "__main__":
    main()
