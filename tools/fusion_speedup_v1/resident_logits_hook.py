"""Opt-in vLLM EngineCore hook for one-pass candidate score gathering.

The normal vLLM API returns a processed logprob object and releases the
post-logits-processor row to the caller. This hook retains each in-flight row
on its originating GPU and exposes a deliberately narrow Unix-socket API.
Callers obtain a capture generation, then gather token logprobs from exactly
that generation. It never returns a full vocabulary row and never runs a
second model forward.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import struct
import threading
from typing import Any
from collections import OrderedDict

import torch


_MAX_MESSAGE_BYTES = 1 << 20
_STORE: "_ResidentLogitsStore | None" = None
_STORE_LOCK = threading.Lock()


def install() -> None:
    """Capture vLLM's processed sampling logits in this EngineCore process."""

    sampler_module = __import__("vllm.v1.sample.sampler", fromlist=["Sampler"])
    sampler_type = sampler_module.Sampler
    if getattr(sampler_type, "_jmuse_resident_logits_installed", False):
        return
    original = sampler_type.apply_logits_processors

    def process_then_capture(
        self: object,
        logits: torch.Tensor,
        sampling_metadata: object,
        predict_bonus_token: bool,
    ) -> torch.Tensor:
        processed = original(self, logits, sampling_metadata, predict_bonus_token)
        store = _get_store()
        if store is not None:
            store.capture(processed)
        return processed

    sampler_type.apply_logits_processors = process_then_capture
    sampler_type._jmuse_resident_logits_installed = True


def _get_store() -> "_ResidentLogitsStore | None":
    global _STORE
    socket_path = os.getenv("JMUSE_FUSION_RESIDENT_LOGITS_SOCKET", "").strip()
    if not socket_path:
        return None
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = _ResidentLogitsStore(Path(socket_path))
            _STORE.start()
        return _STORE


class _ResidentLogitsStore:
    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        self._lock = threading.Lock()
        self._captures: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = (
            OrderedDict()
        )
        self._generation = 0
        self._max_captures = int(
            os.getenv("JMUSE_FUSION_RESIDENT_MAX_CAPTURES", "64")
        )
        if self._max_captures <= 0:
            raise ValueError("JMUSE_FUSION_RESIDENT_MAX_CAPTURES must be positive")

    def start(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        # The path is generated per spawned experiment worker.  Remove only a
        # stale socket at that exact path, never a directory or glob.
        try:
            if self.socket_path.exists() or self.socket_path.is_symlink():
                self.socket_path.unlink()
        except FileNotFoundError:
            pass
        thread = threading.Thread(
            target=self._serve,
            name="jmuse-resident-logits",
            daemon=True,
        )
        thread.start()

    def capture(self, logits: torch.Tensor) -> int:
        if logits.ndim != 2:
            raise RuntimeError(
                f"resident logits hook expects [batch,vocab], got {tuple(logits.shape)}"
            )
        # ``logits`` is owned by vLLM and may be modified or reused after this
        # hook returns. Keep an independent post-processor GPU copy so the
        # gathered entries and normalizer exactly match vLLM's
        # ``logprob_token_ids`` score space. This is a device-to-device copy
        # only; no full vocabulary leaves the GPU.
        with self._lock:
            captured = logits.detach().clone()
            self._generation += 1
            generation = self._generation
            self._captures[generation] = (
                captured,
                torch.logsumexp(captured.float(), dim=-1).detach(),
            )
            while len(self._captures) > self._max_captures:
                self._captures.popitem(last=False)
            return generation

    def _serve(self) -> None:
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(self.socket_path))
            server.listen(8)
            while True:
                connection, _ = server.accept()
                with connection:
                    try:
                        request = _recv_json(connection)
                        response = self._handle(request)
                    except Exception as exc:
                        response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    _send_json(connection, response)
        finally:
            server.close()
            try:
                self.socket_path.unlink()
            except FileNotFoundError:
                pass

    def _handle(self, request: dict[str, Any]) -> dict[str, Any]:
        operation = request.get("operation")
        if operation == "latest_generation":
            with self._lock:
                if self._generation <= 0:
                    raise RuntimeError("no first-pass logits have been captured")
                return {"ok": True, "generation": self._generation}
        if operation != "gather":
            raise ValueError(
                "resident logits operation must be 'latest_generation' or 'gather'"
            )
        generation = int(request["generation"])
        token_ids = list(dict.fromkeys(int(value) for value in request["token_ids"]))
        if len(token_ids) > 4096:
            raise ValueError("resident logits gather accepts at most 4096 token IDs")
        row = int(request.get("row", 0))
        with self._lock:
            capture = self._captures.get(generation)
            if capture is None:
                raise RuntimeError(
                    "resident logits capture is missing or already consumed: "
                    f"generation={generation}"
                )
            logits, log_z = capture
            if not 0 <= row < int(logits.shape[0]):
                raise IndexError(f"row {row} outside captured batch size {int(logits.shape[0])}")
            vocab_size = int(logits.shape[1])
            if any(token_id < 0 or token_id >= vocab_size for token_id in token_ids):
                raise IndexError(f"token ID outside captured vocabulary size {vocab_size}")
            token_tensor = torch.tensor(token_ids, device=logits.device, dtype=torch.long)
            selected = logits[row].index_select(0, token_tensor).float() - log_z[row]
            values = [float(value) for value in selected.cpu().tolist()]
            # A capture belongs to one top->gather transaction. Releasing it
            # here bounds GPU memory without allowing another request to reuse it.
            self._captures.pop(generation, None)
        return {
            "ok": True,
            "generation": generation,
            "vocab_size": vocab_size,
            "logprobs": {str(token_id): value for token_id, value in zip(token_ids, values)},
        }


def _recv_exact(connection: socket.socket, length: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("resident logits socket closed mid-message")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_json(connection: socket.socket) -> dict[str, Any]:
    length = struct.unpack("!I", _recv_exact(connection, 4))[0]
    if not 0 < length <= _MAX_MESSAGE_BYTES:
        raise ValueError(f"invalid resident logits message length {length}")
    payload = json.loads(_recv_exact(connection, length).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("resident logits request must be an object")
    return payload


def _send_json(connection: socket.socket, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
    connection.sendall(struct.pack("!I", len(encoded)) + encoded)
