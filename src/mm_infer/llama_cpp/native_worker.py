"""Framed client for a persistent, isolated llama.cpp CUDA model process."""
import json
import os
from mm_infer.observability.run_log import event, worker_ipc
from pathlib import Path
import selectors
import subprocess
import threading
import time

from .worker import LlamaCppWorker


class NativeLlamaWorker:
    candidates = staticmethod(LlamaCppWorker.candidates)

    @staticmethod
    def _noop_metrics():
        return None

    @staticmethod
    def _cuda_worker_env(gpu: str) -> dict[str, str]:
        """Select a worker GPU without breaking an inherited device mask.

        ``gpu`` is a logical index when the parent already restricts
        ``CUDA_VISIBLE_DEVICES`` and a physical index otherwise.  Replacing a
        parent mask with ``0`` would silently redirect an isolated worker to
        the host's first GPU.
        """
        worker_env = dict(os.environ)
        inherited = worker_env.get("CUDA_VISIBLE_DEVICES", "").strip()
        if inherited:
            visible = [item.strip() for item in inherited.split(",") if item.strip()]
            try:
                logical = int(gpu)
            except ValueError as exc:
                raise ValueError(f"GPU index must be numeric with a device mask: {gpu!r}") from exc
            if not 0 <= logical < len(visible):
                raise ValueError(
                    f"logical GPU {logical} is outside CUDA_VISIBLE_DEVICES={inherited!r}"
                )
            # Each worker is a separate process.  Pass only its selected
            # physical device so logical GPU 1 does not silently resolve to
            # device 0 inside the worker.
            worker_env["CUDA_VISIBLE_DEVICES"] = visible[logical]
        else:
            worker_env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        return worker_env

    def __init__(self, model, *, gpu, context=8192, sequences=16, role="model", binary=None):
        root = Path(__file__).resolve().parents[3]
        binary = binary or os.environ.get("MM_INFER_LLAMA_NATIVE_BINARY", str(root / "var/bin/llama-native-worker"))
        self.log_path = Path(os.getenv("MM_INFER_LOG_RUN_DIR") or root / "var/run") / f"llama-native-{role}-{os.getpid()}.log"
        self.gpu = str(gpu)
        self.role = str(role)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("a")
        self.lock = threading.Lock()
        self.metrics = {}
        self.collect_metrics = os.getenv("MM_INFER_PHASE3_WORKER_METRICS", "1") != "0"
        worker_env = self._cuda_worker_env(str(gpu))
        # Graph replay is validated for the supported tree shapes.  Keep an
        # explicit opt-out for driver/model combinations that cannot capture.
        if os.getenv("MM_INFER_LLAMA_CUDA_GRAPHS", "1") != "0":
            worker_env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
        else:
            worker_env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        try:
            self.process = subprocess.Popen(
                [binary, str(model), str(context), str(sequences)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                bufsize=0, env=worker_env)
        except BaseException:
            self.log.close()
            raise
        self.selector = selectors.DefaultSelector()
        event("worker_started", role=role, worker_pid=self.process.pid, stderr_file=self.log_path.name,
              cuda_visible_devices=worker_env["CUDA_VISIBLE_DEVICES"], context=context, sequences=sequences)
        self.selector.register(self.process.stdout, selectors.EVENT_READ)

    @worker_ipc(None)
    def request(self, payload):
        with self.lock:
            started = time.perf_counter()
            if self.process.poll() is not None:
                raise RuntimeError(f"llama.cpp worker exited; see {self.log_path}")
            # The worker protocol is newline-delimited JSON.  Compact encoding
            # reduces pipe traffic for tree paths and candidate arrays without
            # changing the wire fields or their types.
            frame = memoryview((json.dumps(payload, separators=(",", ":")) + "\n").encode())
            while frame:
                written = self.process.stdin.write(frame)
                if not written:
                    raise RuntimeError("llama.cpp worker closed its input")
                frame = frame[written:]
            self.process.stdin.flush()
            if not self.selector.select(120):
                self.process.kill()
                raise TimeoutError(f"llama.cpp worker timeout; see {self.log_path}")
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"llama.cpp worker closed its output; see {self.log_path}")
            response = json.loads(line)
            if "error" in response:
                raise RuntimeError(response["error"])
            result = response["result"]
            if self.collect_metrics:
                def record():
                    metric = self.metrics.setdefault(payload["op"], {"calls": 0, "wall_seconds": 0.0, "native_seconds": 0.0})
                    metric["calls"] += 1
                    metric["wall_seconds"] += time.perf_counter()-started
                    metric["native_seconds"] += result.get("_native_seconds", 0.0)
            else:
                # Bind a no-op once per response instead of branching inside
                # every binary-frame return path.
                record = self._noop_metrics
            if "binary_logits" in result:
                import numpy as np
                info = result["binary_logits"]
                size = info["bytes"]
                if info["format"] != "f32le" or size != 4*info["rows"]*info["cols"] or not 0 <= size <= 512*1024*1024:
                    self.process.kill()
                    raise RuntimeError("invalid binary logits frame")
                deadline = time.monotonic()+120
                body = bytearray(size)
                offset = 0
                while offset < size:
                    remaining = deadline-time.monotonic()
                    if remaining <= 0 or not self.selector.select(remaining):
                        self.process.kill()
                        raise TimeoutError("binary logits frame timed out")
                    chunk = self.process.stdout.read(min(size-offset, 1024*1024))
                    if not chunk:
                        raise RuntimeError("worker closed binary logits frame")
                    body[offset:offset + len(chunk)] = chunk
                    offset += len(chunk)
                values = np.frombuffer(body, dtype="<f4").reshape(info["rows"], info["cols"])
                record()
                return {"logits": values}
            if "binary_tree" in result:
                import numpy as np
                info = result["binary_tree"]
                size = int(info["bytes"])
                rows = int(info["rows"])
                top_k = int(info["top_k"])
                if (info["format"] != "i32f32f32" or rows < 0 or top_k < 1
                        or size != rows * top_k * 12 or size > 512 * 1024 * 1024):
                    self.process.kill()
                    raise RuntimeError("invalid binary tree frame")
                deadline = time.monotonic() + 120
                body = bytearray(size)
                offset = 0
                while offset < size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not self.selector.select(remaining):
                        self.process.kill()
                        raise TimeoutError("binary tree frame timed out")
                    chunk = self.process.stdout.read(min(size-offset, 1024*1024))
                    if not chunk:
                        raise RuntimeError("worker closed binary tree frame")
                    body[offset:offset + len(chunk)] = chunk
                    offset += len(chunk)
                # The wire record is exactly 12 bytes.  A structured view keeps
                # all three fields strided over the same buffer and avoids three
                # full-array copies before the public row conversion.
                record_dtype = np.dtype([
                    ("token_id", "<i4"),
                    ("logit", "<f4"),
                    ("log_normalizer", "<f4"),
                ])
                records = np.frombuffer(body, dtype=record_dtype).reshape(rows, top_k)
                token_ids = records["token_id"]
                logits = records["logit"]
                norms = records["log_normalizer"][:, 0]
                record()
                # Keep the structured NumPy views intact.  The old path built
                # three Python lists and a dict per row before Phase3 turned
                # them back into tuples; that allocation was visible in tree
                # profiling.  NativeLlamaTreeRounds accepts this compact form
                # and the legacy row-list remains supported for HTTP workers.
                return {"rows": {"token_ids": token_ids,
                                  "logits": logits,
                                  "log_normalizers": norms},
                        "unique_tree_rows": result.get("unique_tree_rows", 0),
                        "fallback_recurrent": bool(result.get("fallback_recurrent", False))}
            record()
            return result

    def health(self):
        return self.request({"op": "health"})

    def stats(self):
        return self.request({"op": "stats"})

    def logits(self, request_id, prefix):
        return self.request({"op": "logits", "request_id": request_id,
                             "prefix": list(prefix)})["logits"]

    def logits_batch(self, prefixes):
        return self.request({"op": "logits_batch", "binary": True, "entries": [
            {"request_id": request_id, "prefix": list(prefix)}
            for request_id, prefix in prefixes.items()]})["logits"]

    def generate(self, prompt, *, max_tokens=1, n_probs=64, logit_bias=None,
                 request_id="default", **kwargs):
        if max_tokens not in (0, 1):
            raise NotImplementedError("native execution is one scheduled forward at a time")
        return self.request({"op": "generate", "request_id": request_id,
                             "prefix": list(prompt), "max_tokens": max_tokens,
                             "top_k": n_probs, "logit_bias": logit_bias or []})

    def score_tokens(self, prefix, *, top_k=64, request_id="default"):
        return self.generate(prefix, n_probs=top_k, request_id=request_id)

    def score_tree(self, request_id, prefix, paths, top_k):
        return self.request({"op": "tree", "request_id": request_id,
                             "prefix": list(prefix), "paths": list(map(list, paths)),
                             "top_k": top_k,
                             "binary": os.getenv("MM_INFER_LLAMA_BINARY_TREE", "1") == "1"})

    def commit(self, request_id, tokens):
        return self.request({"op": "commit", "request_id": request_id, "tokens": list(tokens)})

    def abort(self, request_id):
        self.request({"op": "abort", "request_id": request_id})

    def close(self):
        if self.process.poll() is None:
            if not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            stream.close()
        self.selector.close()
        event("worker_closed", role=self.role, worker_pid=self.process.pid, worker_returncode=self.process.returncode)
        self.log.close()
