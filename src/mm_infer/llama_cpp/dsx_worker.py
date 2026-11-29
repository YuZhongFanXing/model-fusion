"""DSX Main adapter for the Phase2/Phase3 native executor.

The formal native route uses Phase3's sparse diff: the DSX worker returns the
Main device argmax plus scores for the candidate IDs selected by Base/Domain.
Grammar constraints and ambiguous sparse winners can require the resident
full vocabulary scores, returned in one binary float32 frame.
``logits_batch`` remains only as an explicit compatibility API for old callers;
the scheduler bridge does not call it when sparse mode is enabled.
"""
from __future__ import annotations

import json
import math
import os
from mm_infer.observability.run_log import event, worker_ipc
import selectors
import subprocess
import threading
import time
from pathlib import Path


class SparseSelectionNeedsFullScores(ValueError):
    """A penalized Main argmax can expose an unknown winner outside candidates."""


def choose_sparse_token(response: dict, *, token_ids: list[int], deltas: list[float], full_logits=None) -> int:
    """Choose a token from Main argmax plus Phase3 sparse logit deltas."""
    if len(token_ids) != len(deltas):
        raise ValueError("sparse token IDs and deltas must be aligned")
    if len(set(token_ids)) != len(token_ids) or any(type(t) is not int or t < 0 for t in token_ids):
        raise ValueError('sparse candidate IDs must be unique nonnegative integers')
    if any(not math.isfinite(d) for d in deltas):
        raise ValueError('sparse deltas must be finite')
    main_id = response.get("next_token_id")
    main_value = response.get("main_argmax_logit")
    candidate_ids = response.get("candidate_ids")
    candidate_values = response.get("candidate_logits")
    if not isinstance(main_id, int) or not isinstance(main_value, (int, float)):
        raise ValueError("candidate response lacks Main argmax score")
    if not token_ids and full_logits is None:
        # An empty SparseDiff means Phase3 has no correction for this step.
        # The DSX worker already computed Main argmax on device.
        return int(main_id)
    if token_ids and (candidate_ids != token_ids or not isinstance(candidate_values, list)):
        raise ValueError("candidate response does not match SparseDiff IDs")
    if token_ids and (len(candidate_values) != len(token_ids) or any(not math.isfinite(v) for v in candidate_values)):
        raise ValueError('invalid candidate logits')
    corrections = dict(zip(token_ids, deltas))
    if full_logits is not None:
        import numpy as np
        values = np.asarray(full_logits, dtype=np.float64).copy()
        if values.ndim != 1 or any(t >= len(values) for t in token_ids) or np.isnan(values).any() or not np.isfinite(values).any():
            raise ValueError('invalid full vocabulary scores')
        values[token_ids] += deltas
        return int(values.argmax())
    best_id, best_value = main_id, float(main_value) + corrections.get(main_id, 0.0)
    for token_id, value, delta in zip(token_ids, candidate_values, deltas, strict=True):
        score = float(value) + float(delta)
        if score > best_value or (score == best_value and token_id < best_id):
            best_id, best_value = int(token_id), score
    if corrections.get(main_id, 0.0) < 0 and best_value <= float(main_value):
        raise SparseSelectionNeedsFullScores('penalized Main argmax requires full scores or an outside-candidate maximum')
    return best_id


class DsxMainWorker:
    choose_sparse_token = staticmethod(choose_sparse_token)

    def _bump_metric(self, name: str, amount: float = 1) -> None:
        # Unit tests use a lightweight object without running __init__; keep
        # diagnostic counters optional and out of the protocol hot path.
        if not getattr(self, "collect_metrics", False):
            return
        metrics = getattr(self, "metrics", None)
        if metrics is not None:
            metrics[name] = metrics.get(name, 0) + amount

    @staticmethod
    def candidates(response: dict) -> list[dict]:
        """Match the worker result shape expected by SchedulerBridge."""
        return [
            {"token_id": row.get("id", row.get("token_id")),
             "logprob": row.get("logprob"), "candidates": []}
            for row in response.get("completion_probabilities", [])
        ]

    def __init__(self, model: str, *, gpu: str = "0", context: int = 2048,
                 chunk: int = 512, role: str = "main", binary=None, rank=None,
                 arena_gb=None, main_gb=None, aux_gb=None):
        self.model = str(model)
        self.rank = rank if rank is not None else os.environ["MM_INFER_DSX_RANK"]
        binary = binary or os.environ.get(
            "MM_INFER_DSX_WORKER_BINARY",
            "/root/my_project/models/dsx/target/release/main-forward-worker")
        arena_gb = float(os.getenv('MM_INFER_DSX_ARENA_GB', '20')) if arena_gb is None else arena_gb
        main_gb = float(os.getenv('MM_INFER_DSX_MAIN_GB', '-2')) if main_gb is None else main_gb
        aux_gb = float(os.getenv('MM_INFER_DSX_AUX_GB', '0')) if aux_gb is None else aux_gb
        args = [binary, "--model", self.model, "--rank", self.rank,
                "--ctx", str(context), "--chunk", str(chunk),
                "--arena-gb", str(arena_gb), "--main-gb", str(main_gb), "--aux-gb", str(aux_gb)]
        reserve_gb = float(os.getenv("MM_INFER_DSX_HOST_RESERVE_GB", "20"))
        if arena_gb > 0 and reserve_gb > 0:
            available_gb = self._mem_available_gb()
            if available_gb is not None and arena_gb + reserve_gb > available_gb:
                raise RuntimeError(
                    "DSX host arena would exceed the memory budget: "
                    f"arena={arena_gb:.1f} GiB + reserve={reserve_gb:.1f} GiB "
                    f"> MemAvailable={available_gb:.1f} GiB; "
                    "lower MM_INFER_DSX_ARENA_GB or raise "
                    "MM_INFER_DSX_HOST_RESERVE_GB only for standalone DSX"
                )
        env = dict(os.environ)
        # The Rust DSX child is launched from vLLM's Python environment, but
        # cudarc does not receive Python's package loader paths automatically.
        # Add the locally installed CUDA libraries to the child only; this does
        # not change vLLM or the Phase2/Phase3 execution path.
        cuda_lib_dirs = (
            "/root/my_project/.venv/lib/python3.11/site-packages/nvidia/cublas/lib",
            "/root/my_project/.venv/lib/python3.11/site-packages/nvidia/cuda_runtime/lib",
            "/root/my_project/phase3-code/jmuse-fusion/.venv/lib/python3.12/site-packages/nvidia/cublas/lib",
            "/root/my_project/phase3-code/jmuse-fusion/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib",
        )
        existing_lib_dirs = [item for item in cuda_lib_dirs if Path(item).is_dir()]
        if existing_lib_dirs:
            inherited_lib_path = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(
                existing_lib_dirs + ([inherited_lib_path] if inherited_lib_path else [])
            )
        configured_visible = os.getenv("MM_INFER_DSX_VISIBLE_GPUS", "").strip()
        if configured_visible:
            env["CUDA_VISIBLE_DEVICES"] = configured_visible
            env["DSX_MAIN_GPU"] = os.getenv("MM_INFER_DSX_MAIN_GPU", str(gpu))
        inherited = env.get("CUDA_VISIBLE_DEVICES", "").strip()
        if inherited:
            visible = [item.strip() for item in inherited.split(",") if item.strip()]
            logical = int(gpu)
            if not 0 <= logical < len(visible):
                raise ValueError(f"DSX logical GPU {logical} outside {inherited!r}")
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # Candidate KV rewind relies on a fixed expert placement.  The worker
        # therefore rejects adaptive residency and keeps the validated static
        # rank placement.
        env["DSX_ADAPT"] = "0"
        # DSX's own reference runner uses one prompt prefill followed by
        # recurrent step decode. Keep the native Phase3 worker on that path by
        # default; append/full replay remain explicit diagnostic modes.
        env.setdefault("DSX_CANDIDATE_KV_MODE", os.getenv("DSX_CANDIDATE_KV_MODE", "step"))
        env.setdefault("DSX_CANDIDATE_INCREMENTAL_PREPARE",
                       os.getenv("DSX_CANDIDATE_INCREMENTAL_PREPARE", "1"))
        # The CPU/GPU handoff is on the critical path for one-token decode.
        # The DSX spin wait changes scheduling latency only; it does not alter
        # model arithmetic or token selection. Keep it configurable for hosts
        # where CPU power usage matters more than latency.
        env.setdefault("DSX_SPIN_WAIT", os.getenv("MM_INFER_DSX_SPIN_WAIT", "1"))
        log_root = Path(os.getenv("MM_INFER_LOG_RUN_DIR") or Path(__file__).resolve().parents[3] / "var/run")
        log_root.mkdir(parents=True, exist_ok=True)
        self.log_path = log_root / f"dsx-{role}-{os.getpid()}.log"
        self.log = self.log_path.open("a")
        self.lock = threading.Lock()
        # A prepared prefix is consumable exactly once.  The first prefix of a
        # request is a full prefill; later prefixes may use the DSX step path
        # when the validated incremental mode is enabled.
        self._prepared_prefixes: dict[str, tuple[int, ...]] = {}
        self.collect_metrics = os.getenv("MM_INFER_PHASE3_WORKER_METRICS", "1") != "0"
        self.metrics = {
            "calls": 0, "wall_seconds": 0.0,
            "prepare_calls": 0, "prepare_exact": 0,
            "candidate_calls": 0, "candidate_exact": 0,
            "candidate_mismatch": 0, "abort_calls": 0,
        }
        try:
            self.process = subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self.log, bufsize=0, env=env)
        except BaseException:
            self.log.close()
            raise
        self.selector = selectors.DefaultSelector()
        event("worker_started", role=role, worker_pid=self.process.pid, stderr_file=self.log_path.name,
              cuda_visible_devices=env["CUDA_VISIBLE_DEVICES"], context=context, chunk=chunk)
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self._health = self._request({"op": "health", "request_id": "health"})
        if not self._health.get("ok"):
            self.close()
            raise RuntimeError(f"DSX worker health failed: {self._health}")

    @staticmethod
    def _mem_available_gb() -> float | None:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1_000_000.0
        except (OSError, ValueError, IndexError):
            return None
        return None

    @worker_ipc("main")
    def _request(self, payload: dict) -> dict:
        with self.lock:
            started = time.perf_counter()
            if self.process.poll() is not None:
                raise RuntimeError(f"DSX worker exited; see {self.log_path}")
            wire = dict(payload)
            wire.pop("_started", None)
            self.process.stdin.write((json.dumps(wire, separators=(",", ":")) + "\n").encode())
            self.process.stdin.flush()
            timeout_s = float(os.getenv("MM_INFER_DSX_TIMEOUT_S", "900"))
            if not self.selector.select(timeout_s):
                self.process.kill()
                raise TimeoutError(f"DSX worker timeout; see {self.log_path}")
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"DSX worker closed output; see {self.log_path}")
            result = json.loads(line)
            if not result.get("ok", False):
                if 'MM_INFER_REQUEST_CANCELLED' in str(result.get('error', '')):
                    from mm_infer.execution.cancellation import InferenceCancelled
                    raise InferenceCancelled(str(result['error']))
                raise RuntimeError(result.get("error", "DSX forward failed"))
            binary = result.get("binary_logits")
            if binary is not None:
                import numpy as np
                size = int(binary.get("bytes", -1))
                rows = int(binary.get("rows", -1))
                cols = int(binary.get("cols", -1))
                if (binary.get("format") != "f32le" or rows < 0 or cols < 1
                        or size != rows * cols * 4 or size > 512 * 1024 * 1024):
                    self.process.kill()
                    raise RuntimeError("invalid DSX binary logits frame")
                body = bytearray(size)
                offset = 0
                deadline = time.monotonic() + float(os.getenv("MM_INFER_DSX_TIMEOUT_S", "900"))
                while offset < size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not self.selector.select(remaining):
                        self.process.kill()
                        raise TimeoutError("DSX binary logits frame timed out")
                    chunk = self.process.stdout.read(min(size - offset, 1024 * 1024))
                    if not chunk:
                        raise RuntimeError("DSX worker closed binary logits frame")
                    body[offset:offset + len(chunk)] = chunk
                    offset += len(chunk)
                result["logits"] = np.frombuffer(body, dtype="<f4").reshape(rows, cols)
            if self.collect_metrics and wire.get("op") != "health":
                self.metrics["calls"] = self.metrics.get("calls", 0) + 1
                self.metrics["wall_seconds"] = self.metrics.get("wall_seconds", 0.0) + time.perf_counter() - started
            return result

    def health(self) -> dict:
        return {"status": "ok", "vocab_size": self._health.get("vocab_size"),
                "engine": "dsx"}

    def logits_batch(self, prefixes: dict[str, list[int]]):
        if os.getenv("MM_INFER_DSX_BINARY", "1") == "0":
            import numpy as np
            rows = []
            for request_id, prefix in prefixes.items():
                response = self._request({"request_id": request_id,
                                          "token_ids": list(prefix)})
                values = response.get("logits")
                if not isinstance(values, list) or not values:
                    raise RuntimeError("DSX worker returned no Main logits")
                rows.append(values)
            return np.asarray(rows, dtype=np.float32)
        entries = [{"request_id": request_id, "token_ids": list(prefix)}
                   for request_id, prefix in prefixes.items()]
        response = self._request({"op": "logits_batch", "binary": True, "entries": entries})
        logits = response.get("logits")
        if not hasattr(logits, "shape") or logits.shape[0] != len(entries):
            raise RuntimeError("DSX worker returned an invalid Main logits batch")
        return logits

    def logits(self, request_id: str, prefix: list[int]):
        return self.logits_batch({request_id: prefix})[0]

    def candidate_scores(self, request_id: str, prefix: list[int],
                         candidate_ids: list[int]) -> dict:
        """Return only candidate scores from the DSX worker.

        This is the sparse Phase3 boundary. The worker performs the candidate
        gather on the DSX device and returns only the Phase3 candidate scores.
        """
        rid = str(request_id)
        canonical = tuple(int(value) for value in prefix)
        self._bump_metric("candidate_calls")
        prepared = self._prepared_prefixes.pop(rid, None)
        if prepared != canonical:
            self._bump_metric("candidate_mismatch")
            # Mismatches retain the conservative physical reset and replay.
            # Phase2's logical ledger is untouched.
            self.abort(rid)
        else:
            self._bump_metric("candidate_exact")
        response = self._request({
            "op": "candidate_scores", "request_id": rid,
            "token_ids": list(canonical),
            "candidate_ids": [int(value) for value in candidate_ids],
        })
        if response.get("candidate_ids") is None or response.get("candidate_logits") is None:
            raise RuntimeError("DSX worker returned no candidate scores")
        self._resident_scores = (rid, canonical)
        return response

    def resident_logits(self, request_id: str, prefix: list[int]):
        """Gather exact resident scores without changing the recurrent lineage.

        The worker verifies the physical prefix and returns its last scores.
        """
        import numpy as np
        canonical = tuple(prefix)
        if getattr(self, '_resident_scores', None) != (request_id, canonical):
            raise RuntimeError('resident scores do not match the requested prefix')
        started = time.perf_counter()
        response = self._request({'op': 'resident_logits', 'request_id': request_id,
                                  'token_ids': list(canonical)})
        scores = response.get('logits')
        if (not isinstance(scores, np.ndarray) or scores.shape != (1, self._health['vocab_size'])
                or not np.isfinite(scores).all()):
            raise RuntimeError('invalid resident vocabulary scores')
        self._bump_metric('resident_gathers')
        self._bump_metric('resident_gather_bytes', scores.nbytes)
        self._bump_metric('resident_gather_seconds', time.perf_counter() - started)
        return scores[0]

    def prepare_prefix(self, request_id: str, prefix: list[int]) -> None:
        """Run and retain the Main prefix forward for a later sparse gather.

        The first request prefix is fully prefetched; later prefixes for the
        same request use the configured DSX recurrent step path by default.
        The following ``candidate_scores`` call with the same request/prefix
        reuses the resident state and gathers candidates without a second
        forward.
        """
        # DSX's reference runner uses recurrent step decode after the initial
        # prompt prefill. Set DSX_CANDIDATE_INCREMENTAL_PREPARE=0 to force an
        # atomic reset + full replay for diagnostics.
        canonical = tuple(int(value) for value in prefix)
        self._resident_scores = None
        self._bump_metric("prepare_calls")
        incremental = os.getenv("DSX_CANDIDATE_INCREMENTAL_PREPARE", "1") == "1"
        response = self._request({
            "op": "prepare_prefix",
            "request_id": str(request_id),
            "token_ids": list(canonical),
            "force_reset": not incremental,
        })
        if response.get("token_count") != len(prefix):
            raise RuntimeError("DSX prepare_prefix returned an invalid token count")
        self._prepared_prefixes[str(request_id)] = canonical
        self._bump_metric("prepare_exact")

    def abort(self, request_id: str):
        # Release the complete parked KV state when Phase2 retires a request.
        # This keeps a long-lived Gateway from accumulating pinned host memory.
        rid = str(request_id)
        self._bump_metric("abort_calls")
        self._prepared_prefixes.pop(rid, None)
        self._resident_scores = None
        self._request({"op": "abort", "request_id": rid})

    def stats(self):
        return {"engine": "dsx", **self.metrics}

    def close(self):
        if getattr(self, "process", None) is None:
            return
        if self.process.poll() is None:
            if self.process.stdin and not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            if stream:
                stream.close()
        if getattr(self, "selector", None):
            self.selector.close()
        self._prepared_prefixes.clear()
        if getattr(self, "log", None):
            self.log.close()
            event("worker_closed", role="main", worker_pid=self.process.pid,
                  worker_returncode=self.process.returncode)
