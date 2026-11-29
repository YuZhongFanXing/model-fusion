"""Parent-side worker process lifecycle and IPC; no engine execution."""
from __future__ import annotations

from mm_infer.observability import latency_trace as latency
import time

from dataclasses import asdict, dataclass, field
import multiprocessing as mp
import socket
from mm_infer.protocol.native_gate import concrete_request_ids, recv_frame, send_frame
from multiprocessing.connection import wait as wait_connections
import threading
from typing import Any


@dataclass(frozen=True)
class WorkerConfig:
    name: str
    model: str
    device_selector: str
    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    tensor_parallel_size: int
    max_logprobs: int
    enable_prefix_caching: bool
    enforce_eager: bool
    project_root: str
    speculative_enabled: bool = False
    speculative_method: str = "ngram_gpu"
    num_speculative_tokens: int = 3
    prompt_lookup_min: int = 2
    prompt_lookup_max: int = 5
    speculative_token_tree: str | None = None


@dataclass
class PendingDualVllmWorker:
    name: str
    process: Any
    connection: Any
    gate_connection: Any
    _transferred: bool = False
    _closed: bool = False

    def wait_ready(self, *, timeout_s: float = 900.0) -> "DualVllmWorker":
        if self._transferred:
            raise RuntimeError(f"{self.name} vLLM worker readiness already consumed")
        if self._closed:
            raise RuntimeError(f"{self.name} vLLM worker launch is closed")
        try:
            readable = wait_connections((self.connection, self.process.sentinel), timeout=timeout_s)
            if self.connection not in readable:
                exited = self.process.sentinel in readable
                self.close()
                reason = "exited before becoming ready" if exited else "did not become ready"
                raise RuntimeError(f"{self.name} vLLM worker {reason}")
            ready = self.connection.recv()
        except (EOFError, OSError) as exc:
            self.close()
            raise RuntimeError(
                f"{self.name} vLLM worker exited before becoming ready"
            ) from exc
        if ready.get("type") != "ready":
            error = ready.get("error", ready)
            self.close()
            raise RuntimeError(f"{self.name} vLLM worker load failed: {error}")
        self._transferred = True
        return DualVllmWorker(
            name=self.name,
            process=self.process,
            connection=self.connection,
            gate_connection=self.gate_connection,
            lock=threading.Lock(),
            vocab_size=int(ready["vocab_size"]),
            pid=int(ready["pid"]),
            max_num_batched_tokens=int(ready.get("max_num_batched_tokens", 1024)),
        )

    def close(self) -> None:
        if self._transferred or self._closed:
            return
        self._closed = True
        try:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=5)
        finally:
            self.connection.close()
            self.gate_connection.close()


@dataclass
class DualVllmWorker:
    name: str
    process: Any
    connection: Any
    gate_connection: Any
    lock: threading.Lock
    vocab_size: int
    pid: int
    _inflight: bool = False
    _gate_generation: int = 0
    _gate_request_ids: tuple[str, ...] = ()
    _finished_request_ids: set[str] = field(default_factory=set)
    max_num_batched_tokens: int = 1024
    last_num_cached_tokens: int | None = None
    last_num_cached_tokens_by_request: dict[str, int] | None = None

    @classmethod
    def launch(cls, config: WorkerConfig) -> PendingDualVllmWorker:
        from .dual_vllm_worker import _worker_main

        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        gate_hub, gate_engine = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        gate_hub.set_inheritable(False)
        gate_engine.set_inheritable(True)
        process = context.Process(
            target=_worker_main,
            args=(child, gate_engine, asdict(config)),
            name=f"mm-infer-{config.name}-vllm-worker",
        )
        try:
            process.start()
        except BaseException:
            child.close()
            gate_engine.close()
            parent.close()
            gate_hub.close()
            raise
        child.close()
        gate_engine.close()
        return PendingDualVllmWorker(
            name=config.name,
            process=process,
            connection=parent,
            gate_connection=gate_hub,
        )

    @classmethod
    def start(cls, config: WorkerConfig, *, timeout_s: float = 900.0) -> "DualVllmWorker":
        return cls.launch(config).wait_ready(timeout_s=timeout_s)

    def gate_send(self, payload: dict[str, Any]) -> None:
        if payload.get("type") == "resolve":
            self._finished_request_ids.update(
                rid for rid, finished in payload.get("finished_by_request", {}).items() if finished
            )
        send_frame(self.gate_connection, payload)

    def gate_recv(self) -> dict[str, Any]:
        return recv_frame(self.gate_connection)

    def begin(self, payload: dict[str, Any]) -> None:
        with self.lock:
            if self._inflight:
                raise RuntimeError(f"{self.name} already has an in-flight command")
            if not self.process.is_alive():
                raise RuntimeError(f"{self.name} vLLM worker exited unexpectedly")
            self._latency_command = (payload if latency.enabled() and payload.get("operation") == "commit_tree" else None)
            if self._latency_command is not None:
                latency.mark("pipe.command.send.start", request_id=payload["request_id"], role=self.name, determination=payload["determination"])
            self.connection.send(payload)
            if self._latency_command is not None:
                latency.mark("pipe.command.send.end", request_id=payload["request_id"], role=self.name, determination=payload["determination"])
            self._inflight = True

    def start_gate(self, payload: dict[str, Any], *, request_ids,
                   top_k: int, positions_by_request=None, tree_by_request=None) -> int:
        ids = concrete_request_ids(request_ids)
        if self._inflight:
            raise RuntimeError(f"{self.name} already has an in-flight command")
        self._gate_generation += 1
        self._gate_request_ids = ids
        arm = {"type": "arm", "generation": self._gate_generation,
               "request_ids": list(ids), "top_k": top_k}
        if positions_by_request is not None:
            arm["positions_by_request"] = positions_by_request
        if tree_by_request is not None:
            arm["tree_by_request"] = tree_by_request
        self.gate_send(arm)
        self.begin({**payload, "generation": self._gate_generation})
        return self._gate_generation

    def receive_capture(self) -> dict[str, Any]:
        message = self.gate_recv()
        if (message.get("type") != "capture"
                or message.get("generation") != self._gate_generation
                or set(message.get("request_ids", ())) != set(self._gate_request_ids)):
            raise RuntimeError(f"{self.name} invalid gate capture: {message!r}")
        return message

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.begin(payload)
        return self.complete()

    def complete(self) -> dict[str, Any]:
        with self.lock:
            if not self._inflight:
                raise RuntimeError(f"{self.name} has no in-flight command")
            try:
                command = getattr(self, "_latency_command", None)
                if command is not None:
                    latency.mark("pipe.ack.read.start", request_id=command["request_id"], role=self.name, determination=command["determination"])
                response = self.connection.recv()
                if command is not None:
                    latency.mark("pipe.ack.read.end", request_id=command["request_id"], role=self.name, determination=command["determination"])
            finally:
                self._inflight = False
        if response.get("type") == "error":
            raise RuntimeError(f"{self.name} vLLM worker failed: {response['error']}")
        if response.get("type") != "result":
            raise RuntimeError(f"{self.name} vLLM worker returned {response!r}")
        if response.get("has_logits") and response.get("generation") != self._gate_generation:
            raise RuntimeError(f"{self.name} native completion generation mismatch")
        cached = response.get("num_cached_tokens")
        if cached is not None and (isinstance(cached, bool) or not isinstance(cached, int) or cached < 0):
            raise RuntimeError(f"{self.name} worker returned invalid cached token count: {cached!r}")
        if "num_cached_tokens" in response:
            self.last_num_cached_tokens = cached
        cached_by_request = response.get("num_cached_tokens_by_request")
        if cached_by_request is not None:
            if not isinstance(cached_by_request, dict):
                raise RuntimeError(
                    f"{self.name} worker returned invalid per-request cache stats"
                )
            normalized: dict[str, int] = {}
            for request_id, value in cached_by_request.items():
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise RuntimeError(
                        f"{self.name} worker returned invalid cached token count "
                        f"for {request_id}: {value!r}"
                    )
                normalized[str(request_id)] = value
            self.last_num_cached_tokens_by_request = normalized
        finished = tuple(self._finished_request_ids)
        self._finished_request_ids.clear()
        for request_id in finished:
            self.request({"operation": "abort_request", "request_id": request_id})
        return response

    def close(self) -> None:
        try:
            if self.process.is_alive():
                if self._inflight:
                    self.process.terminate()
                else:
                    self.connection.send({"operation": "close"})
                    ready = wait_connections((self.connection, self.process.sentinel), timeout=10)
                    if self.connection in ready:
                        response = self.connection.recv()
                        if response.get("type") != "closed":
                            raise RuntimeError(f"{self.name} close failed: {response!r}")
                    elif self.process.is_alive():
                        raise TimeoutError(f"{self.name} did not acknowledge close")
        finally:
            self.process.join(timeout=15)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=5)
            self.connection.close()
            self.gate_connection.close()


def receive_worker_frames(workers: dict[str, DualVllmWorker], *, captures: bool, on_ready=None) -> dict[str, dict[str, Any]]:
    """Wait for either role, observing control failures while the gate is held."""
    pending = {worker.connection: (label, False) for label, worker in workers.items()}
    if captures:
        pending.update({worker.gate_connection: (label, True) for label, worker in workers.items()})
    result = {}
    while pending:
        ready = wait_connections(tuple(pending))
        ready_ns = time.monotonic_ns() if latency.enabled() else None
        for endpoint in ready:
            if endpoint not in pending:
                continue
            label, is_gate = pending[endpoint]
            worker = workers[label]
            command = getattr(worker, "_latency_command", None)
            if not is_gate and command is not None:
                latency.mark("pipe.ack.wait_return", at_ns=ready_ns, request_id=command["request_id"], role=worker.name, determination=command["determination"])
            if is_gate:
                result[label] = worker.receive_capture()
            else:
                response = worker.complete()
                if captures and response.get("has_logits"):
                    raise RuntimeError(f"{label} completed before gate capture: {response!r}")
                result[label] = response
            if on_ready is not None:
                on_ready(label)
            pending.pop(worker.connection, None)
            pending.pop(worker.gate_connection, None)
    return result
