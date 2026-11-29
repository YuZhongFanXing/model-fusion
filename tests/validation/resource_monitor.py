"""Sample device totals and only the manifest's process tree during GPU probes."""
import json
import subprocess
import threading
import time

import psutil


class ResourceMonitor:
    def __init__(self, runtime_dir, output):
        self.runtime_dir, self.output = runtime_dir, output
        self.stopped = threading.Event()

    def __enter__(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stopped.set()
        self.thread.join(timeout=10)

    def run(self):
        with self.output.open('w') as stream:
            while not self.stopped.is_set():
                row = {'timestamp': time.time()}
                processes = {}
                try:
                    for pid_file in self.runtime_dir.glob('*.pid'):
                        try:
                            parent = psutil.Process(int(pid_file.read_text().strip()))
                            for process in [parent, *parent.children(recursive=True)]:
                                processes[process.pid] = process
                        except (psutil.Error, ValueError, OSError):
                            continue
                    rss, pss = 0, 0
                    for process in processes.values():
                        try:
                            memory = process.memory_full_info()
                            rss += memory.rss
                            pss += memory.pss
                        except psutil.Error:
                            pass
                    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                                   '--format=csv,noheader,nounits'], text=True, timeout=5)
                    row.update(rss_bytes=rss, pss_bytes=pss, owned_pids=sorted(processes),
                               devices=[dict(zip(('index', 'used_mib', 'utilization_percent'), map(int, line.split(','))))
                                        for line in raw.strip().splitlines()])
                except Exception as exc:
                    row['error'] = type(exc).__name__
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                self.stopped.wait(1)
